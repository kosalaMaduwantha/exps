# Local Helm + Jenkins deployment guide

This guide documents the validated local deployment of the gold-prediction services on
minikube using Harbor, the chart in `helm/gold-prediction`, and the Jenkins pipelines in
`ci/jenkins`.

Validated on 2026-11-29 with:

- minikube v1.39.0 / Kubernetes v1.37.0, containerd runtime
- Helm v3.19.0 (host also has Helm v4.2.2; the chart is Helm 3 compatible)
- Harbor v2.15.5 on HTTP port 80
- Jenkins 2.541.3 in a Docker container
- NGINX Gateway Fabric 2.9.1 with Gateway API v1.7.0
- Release `gold-prediction` in namespace `gold`

## What is running

| Component | Address |
|---|---|
| API (Swagger UI) | `http://gold-api.local:30080/docs` |
| Dashboard | `http://gold.local:30080/` |
| API through Gateway | `http://192.168.49.2:30080` with `Host: gold-api.local` |
| Dashboard through Gateway | `http://192.168.49.2:30080` with `Host: gold.local` |
| Jenkins | `http://localhost:8080` |
| Harbor UI | `http://harbor.local` (or `http://localhost`) |

The current deployment uses NGINX Gateway Fabric, and the API/dashboard Services are
`ClusterIP`. The Gateway data-plane NodePort is fixed at `30080`.

Add the hostnames to `/etc/hosts` for browser access:

```bash
echo "192.168.49.2 gold.local gold-api.local" | sudo tee -a /etc/hosts
```

Then open `http://gold.local:30080/` and `http://gold-api.local:30080/docs`.

Earlier revisions exposed the Services directly as dynamic NodePorts. If the gateway is
disabled, read those ports with:

```bash
kubectl -n gold get services
NODE_IP=$(kubectl get nodes -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}')
echo "API:       http://$NODE_IP:$(kubectl -n gold get svc gold-prediction-api -o jsonpath='{.spec.ports[0].nodePort}')/docs"
echo "Dashboard: http://$NODE_IP:$(kubectl -n gold get svc gold-prediction-dashboard -o jsonpath='{.spec.ports[0].nodePort}')/"
```

At the time of the earlier NodePort validation these were `32045` (API) and `30747`
(dashboard).

## Repository layout

```text
helm/gold-prediction/              Helm chart (API + dashboard)
helm/gold-prediction/values-minikube-gateway.yaml  Local NGINX Gateway example
k8s/storage.yaml                   2 GiB ReadWriteOnce runtime PVC
docs/container_deployment.md       Runtime bundle contents and loader commands
Dockerfile.api                     API image
Dockerfile.dashboard               Dashboard image
compose.yaml                       Local Docker Compose equivalent
ci/jenkins/
  Jenkinsfile.api                  Build/push API image
  Jenkinsfile.dashboard            Build/push dashboard image
  Jenkinsfile.deploy               Production Tanzu deploy pipeline
  Jenkinsfile.local                Local build + Harbor + minikube deploy
  Dockerfile.local                 Jenkins image with Docker CLI, Helm, kubectl
  plugins.txt                      Jenkins plugins
  jenkins.yaml.example             JCasC template with jobs and credentials
```

## Prerequisites

```bash
minikube status
helm version --short
kubectl get nodes
docker ps | grep harbor
curl -s http://localhost/api/v2.0/ping    # Harbor returns "Pong"
```

The runtime bundle must exist locally before deployment:

- `config.json`
- `data/intermediate/` (all nine CSVs)
- `data/processed/`
- `artifacts/frozen/` (active model bundles)
- `artifacts/serving_v2/`

`docs/container_deployment.md` explains the expected contents.

## One-time setup

### 1. Harbor project and pull robot

Create a private project (`gold-prediction`) and a pull-only robot account. Through the
Harbor UI: **Projects → New Project**, then **Project → Robots → New Robot**.

Or through the API:

```bash
HARBOR_PASS='<admin password>'

curl -u "admin:$HARBOR_PASS" -H 'Content-Type: application/json' \
  -X POST http://localhost/api/v2.0/projects \
  -d '{"project_name":"gold-prediction","public":false}'

curl -u "admin:$HARBOR_PASS" -H 'Content-Type: application/json' \
  -X POST http://localhost/api/v2.0/robots \
  -d '{
    "name":"puller",
    "level":"project",
    "project_name":"gold-prediction",
    "duration":-1,
    "permissions":[{
      "kind":"project",
      "namespace":"gold-prediction",
      "access":[
        {"resource":"repository","action":"pull"},
        {"resource":"artifact","action":"read"}
      ]
    }]
  }'
```

The response contains `name` (`robot$gold-prediction+puller`) and `secret`. Keep the
secret; it is used for the Kubernetes pull secret and the Jenkins credential.

### 2. Let minikube pull over HTTP

Harbor is served over HTTP. Docker on the host already trusts
`192.168.1.11:80` through `/etc/docker/daemon.json`:

```json
{
  "insecure-registries": ["192.168.1.11:80"]
}
```

With the **containerd** runtime, `minikube start --insecure-registry=...` does **not**
configure containerd. Add a registry host configuration inside minikube:

```bash
minikube ssh -- "sudo mkdir -p '/etc/containerd/certs.d/192.168.1.11:80' && \
  printf '%s\n' \
    'server = \"http://192.168.1.11:80\"' \
    '' \
    '[host.\"http://192.168.1.11:80\"]' \
    '  capabilities = [\"pull\", \"resolve\"]' \
  | sudo tee '/etc/containerd/certs.d/192.168.1.11:80/hosts.toml' && \
  sudo systemctl restart containerd"
```

Verify:

```bash
minikube ssh -- curl -s -o /dev/null -w '%{http_code}\n' http://192.168.1.11/v2/
# 401 is expected without credentials; a TLS/protocol error is not.
```

This file is stored in the minikube node and survives `minikube stop/start`. Re-apply it
after `minikube delete`.

### 3. Create and populate the runtime PVC

```bash
kubectl create namespace gold --dry-run=client -o yaml | kubectl apply -f -
kubectl -n gold apply -f k8s/storage.yaml
kubectl -n gold wait --for=condition=Bound pvc/gold-runtime --timeout=180s
```

Populate it with a loader pod (from the repository root):

```bash
kubectl -n gold run gold-runtime-loader \
  --image=busybox:1.36 --restart=Never \
  --overrides='{"spec":{"containers":[{"name":"loader","image":"busybox:1.36","command":["sh","-c","sleep 3600"],"volumeMounts":[{"name":"runtime","mountPath":"/runtime"}]}],"volumes":[{"name":"runtime","persistentVolumeClaim":{"claimName":"gold-runtime"}}]}}'

kubectl -n gold wait --for=condition=Ready pod/gold-runtime-loader --timeout=120s

kubectl -n gold exec gold-runtime-loader -- \
  mkdir -p /runtime/data/intermediate /runtime/data/processed \
           /runtime/artifacts/frozen /runtime/artifacts/serving_v2

kubectl cp config.json gold/gold-runtime-loader:/runtime/config.json
kubectl cp data/intermediate/. gold/gold-runtime-loader:/runtime/data/intermediate
kubectl cp data/processed/. gold/gold-runtime-loader:/runtime/data/processed
kubectl cp artifacts/frozen/. gold/gold-runtime-loader:/runtime/artifacts/frozen
kubectl cp artifacts/serving_v2/. gold/gold-runtime-loader:/runtime/artifacts/serving_v2

# The API runs as UID 10001; make the bundle world-readable
kubectl -n gold exec gold-runtime-loader -- chmod -R a+rX /runtime

# RWO: remove the loader before the API starts
kubectl -n gold delete pod gold-runtime-loader --wait=true
```

## Using the Helm chart

### Values

Create `values-local.yaml`:

```yaml
api:
  image:
    repository: 192.168.1.11:80/gold-prediction/gold-api
    tag: "1.0.0"
    pullPolicy: IfNotPresent
  service:
    type: NodePort
dashboard:
  image:
    repository: 192.168.1.11:80/gold-prediction/gold-dashboard
    tag: "1.0.0"
    pullPolicy: IfNotPresent
  service:
    type: NodePort
  waitForApi:
    enabled: true
    timeoutSeconds: 600
runtime:
  existingClaim: gold-runtime
imagePullSecrets:
  - name: harbor-pull
```

| Value | Default | Purpose |
|---|---|---|
| `api.image.*` / `dashboard.image.*` | `gold-api:local`, `gold-dashboard:local` | Image repository/tag/pull policy |
| `api.service.type` / `dashboard.service.type` | `ClusterIP` | Set `NodePort` for local browser access |
| `api.service.port` / `dashboard.service.port` | `8000` / `8501` | Service port |
| `api.service.nodePort` / `dashboard.service.nodePort` | `null` | Optional fixed NodePort |
| `dashboard.waitForApi.enabled` | `true` | Init container waits for API `/ready` |
| `runtime.existingClaim` | `gold-runtime` | Required; not created by the chart |
| `imagePullSecrets` | `[]` | Private registry pull secret |
| `api.resources` / `dashboard.resources` | `{}` | Set requests/limits in real clusters |

### Pull secret

```bash
kubectl -n gold create secret docker-registry harbor-pull \
  --docker-server=192.168.1.11:80 \
  --docker-username='robot$gold-prediction+puller' \
  --docker-password='<robot secret>'
```

### Install

```bash
helm lint ./helm/gold-prediction -f values-local.yaml

helm upgrade --install gold-prediction ./helm/gold-prediction \
  --namespace gold --create-namespace \
  -f values-local.yaml \
  --wait --timeout 10m
```

### Verify

```bash
kubectl -n gold get pods,svc
kubectl -n gold rollout status deploy/gold-prediction-api
kubectl -n gold rollout status deploy/gold-prediction-dashboard

curl -s "http://$NODE_IP:$(kubectl -n gold get svc gold-prediction-api -o jsonpath='{.spec.ports[0].nodePort}')/ready"
curl -s "http://$NODE_IP:$(kubectl -n gold get svc gold-prediction-dashboard -o jsonpath='{.spec.ports[0].nodePort}')/_stcore/health"

helm test gold-prediction -n gold --timeout 5m
```

The chart's `helm test` pod checks both services from inside the cluster and uses the
configured pull secret. It is removed automatically after success.

### Useful API checks

```bash
API_PORT=$(kubectl -n gold get svc gold-prediction-api -o jsonpath='{.spec.ports[0].nodePort}')
curl -s http://$NODE_IP:$API_PORT/health
curl -s http://$NODE_IP:$API_PORT/ready
curl -s http://$NODE_IP:$API_PORT/models
curl -s http://$NODE_IP:$API_PORT/models/lstm/snapshots
curl -s -X POST http://$NODE_IP:$API_PORT/models/lstm/forecast \
  -H 'Content-Type: application/json' -d '{}'
```

### Updates

`subPath` mounts do not update a running pod. After replacing PVC contents, restart the
API:

```bash
kubectl -n gold rollout restart deploy/gold-prediction-api
```

Scale the API to zero before replacing the bundle so reads never see a partial update.

## Gateway exposure (validated)

The local cluster was also validated through NGINX Gateway Fabric. The full setup is in
[`nginx-gateway.md`](nginx-gateway.md); the short version is:

```bash
# Gateway API CRDs (once per cluster)
kubectl apply -f \
  https://github.com/kubernetes-sigs/gateway-api/releases/download/v1.7.0/standard-install.yaml

# NGINX Gateway Fabric with a fixed NodePort data plane
helm upgrade --install ngf \
  oci://ghcr.io/nginx/charts/nginx-gateway-fabric \
  --namespace nginx-gateway --create-namespace \
  --set nginx.service.type=NodePort \
  --set 'nginx.service.nodePorts[0].port=30080' \
  --set 'nginx.service.nodePorts[0].listenerPort=80' \
  --wait --timeout 10m

# Deploy the services with the gateway values example
helm upgrade --install gold-prediction ./helm/gold-prediction \
  --namespace gold --create-namespace \
  -f values-local.yaml \
  -f helm/gold-prediction/values-minikube-gateway.yaml \
  --wait --timeout 10m
```

`values-minikube-gateway.yaml` creates `gold-gateway`, two `HTTPRoute` objects, and keeps
the API/dashboard Services `ClusterIP`. The hostnames are `gold-api.local` and
`gold.local`.

Verify routing:

```bash
kubectl -n gold get gateway,httproute
NODE_IP=192.168.49.2
curl -s -H 'Host: gold-api.local' http://$NODE_IP:30080/ready
curl -s -o /dev/null -w '%{http_code}\n' -H 'Host: gold.local' http://$NODE_IP:30080/
```

## Jenkins local server

### Build the Jenkins image

```bash
DOCKER_GID=$(stat -c '%g' /var/run/docker.sock)
docker build -f ci/jenkins/Dockerfile.local \
  --build-arg DOCKER_GID="$DOCKER_GID" \
  -t gold-jenkins:local ci/jenkins
```

The image adds Docker CLI, Helm 3, kubectl, Git, Make, and the plugins in
`ci/jenkins/plugins.txt`.

### Prepare Jenkins configuration

Copy `ci/jenkins/jenkins.yaml.example` outside the repository, replace the
`REPLACE_*` values, and keep it out of version control. It defines:

- local admin user (`admin` / `admin` in the validated setup)
- credentials `harbor-user` (push) and `harbor-puller` (pull robot)
- jobs `gold-api-build`, `gold-dashboard-build`, `gold-deploy-local`

Create a flattened kubeconfig so it does not reference host-only certificate paths:

```bash
kubectl config view --raw --flatten > /tmp/jenkins-kubeconfig
```

### Run the server

The container joins the `minikube` Docker network so it can reach the API server at
`192.168.49.2:8443`.

```bash
docker run -d --name gold-jenkins \
  --network minikube \
  -p 8080:8080 -p 50000:50000 \
  -v gold-jenkins-home:/var/jenkins_home \
  -v /var/run/docker.sock:/var/run/docker.sock \
  -v /tmp/jenkins-kubeconfig:/var/jenkins_home/.kube/config:ro \
  -v /tmp/jenkins-config/jenkins.yaml:/var/jenkins_home/casc_configs/jenkins.yaml:ro \
  -v /path/to/gold-prediction:/src/gold-prediction:ro \
  -e CASC_JENKINS_CONFIG=/var/jenkins_home/casc_configs/jenkins.yaml \
  -e JAVA_OPTS='-Djenkins.install.runSetupWizard=false -Dhudson.plugins.git.GitSCM.ALLOW_LOCAL_CHECKOUT=true' \
  --add-host harbor.local:192.168.1.11 \
  gold-jenkins:local
```

The `ALLOW_LOCAL_CHECKOUT` property is required only when the job uses a
`file:///src/...` Git URL. For a real repository URL it can be omitted.

Wait for startup:

```bash
until [ "$(curl -s -o /dev/null -w '%{http_code}' http://localhost:8080/login)" = "200" ]; do sleep 5; done
```

### Trigger the pipelines

Using the Jenkins CLI:

```bash
curl -s -u admin:admin http://localhost:8080/jnlpJars/jenkins-cli.jar -o jenkins-cli.jar

java -jar jenkins-cli.jar -s http://localhost:8080 -auth admin:admin \
  build gold-api-build -f \
  -p HARBOR_HOST=192.168.1.11:80 \
  -p HARBOR_PROJECT=gold-prediction \
  -p HARBOR_CREDENTIALS_ID=harbor-user

java -jar jenkins-cli.jar -s http://localhost:8080 -auth admin:admin \
  build gold-dashboard-build -f \
  -p HARBOR_HOST=192.168.1.11:80 \
  -p HARBOR_PROJECT=gold-prediction \
  -p HARBOR_CREDENTIALS_ID=harbor-user

java -jar jenkins-cli.jar -s http://localhost:8080 -auth admin:admin \
  build gold-deploy-local -f
```

`gold-deploy-local` parameters:

| Parameter | Default | Purpose |
|---|---|---|
| `HARBOR_HOST` | `192.168.1.11:80` | Harbor host and port |
| `HARBOR_PROJECT` | `gold-prediction` | Project for both images |
| `HARBOR_CREDENTIALS_ID` | `harbor-user` | Push credential |
| `HARBOR_PULL_CREDENTIALS_ID` | `harbor-puller` | Pull robot credential |
| `NAMESPACE` | `gold` | Application namespace |
| `RELEASE_NAME` | `gold-prediction` | Helm release |
| `RUNTIME_CLAIM` | `gold-runtime` | Existing populated PVC |
| `IMAGE_TAG` | short Git commit | Image tag |
| `HELM_VALUES` | empty | Optional extra values file, e.g. the gateway example |
| `KUBECONFIG` | `/var/jenkins_home/.kube/config` | Kubeconfig path in the agent |
| `DEPLOY_TIMEOUT` | `10m` | Helm/rollout timeout |
| `SERVICE_TYPE` | `NodePort` | Service exposure; use `ClusterIP` with the Gateway |
| `RUN_HELM_TEST` | `true` | Run the chart test hook |

To deploy through the Gateway from Jenkins:

```bash
java -jar jenkins-cli.jar -s http://localhost:8080 -auth admin:admin \
  build gold-deploy-local -f \
  -p HELM_VALUES=helm/gold-prediction/values-minikube-gateway.yaml \
  -p SERVICE_TYPE=ClusterIP
```

Validated results:

- `gold-api-build` #3 — SUCCESS (pushed `gold-api:<commit>`)
- `gold-dashboard-build` #1 — SUCCESS
- `gold-deploy-local` #2 — SUCCESS (Helm revision 3, both rollouts ready, `helm test` Succeeded)
- `gold-deploy-local` #5 — SUCCESS with
  `HELM_VALUES=helm/gold-prediction/values-minikube-gateway.yaml` and
  `SERVICE_TYPE=ClusterIP` (Helm revision 7, Gateway `PROGRAMMED=True`, both
  HTTPRoutes `Accepted=True`/`ResolvedRefs=True`, API/dashboard 200 through the Gateway,
  unknown host 404, `helm test` Succeeded)

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `ImagePullBackOff` with `http: server gave HTTP response to HTTPS client` | containerd is not configured for the HTTP registry. Re-apply the `hosts.toml` in step 2 and restart containerd. |
| `401 Unauthorized` from Harbor | Wrong robot secret or missing `imagePullSecrets`. Recreate `harbor-pull`. |
| PVC stays `Pending` | StorageClass not ready; check `kubectl get storageclass` and the provisioner pod. |
| API 503 on `/ready` | PVC missing/stale config, data or frozen model; check `kubectl logs deploy/gold-prediction-api`. |
| Dashboard init container times out | API never became ready; inspect the API pod and `/ready`, not the dashboard. |
| `FailedMount` or volume attach error | The RWO claim is already attached to a loader pod on another node. Delete the loader first. |
| Jenkins CLI `403 Jenkins URL is not configured` | Add `unclassified.location.url` to the JCasC file. |
| Git checkout aborted as insecure local directory | Start Jenkins with `-Dhudson.plugins.git.GitSCM.ALLOW_LOCAL_CHECKOUT=true`. |
| `parameter not set` in a pipeline stage | Declarative `params` are not shell environment variables; export them in the `environment` block. |
| Docker CLI missing in Jenkins | Debian `docker.io` may omit the CLI; install the static Docker CLI binary. |

## Mistakes found and fixed

### Chart

1. **Only ClusterIP services** — services could not be reached from the host browser.
   Added `api.service.type`, `dashboard.service.type`, `nodePort`, and annotations.
2. **No external smoke test** — added `templates/tests/test-connection.yaml` and
   `helm test` coverage for API `/ready` and dashboard `/_stcore/health`.
3. **Dashboard could start before the API** — added a `wait-for-api` init container
   with a configurable timeout.
4. **Hard-coded API port in `GOLD_API_URL`** — now follows `api.service.port`.
5. **Missing standard labels** — added Helm/instance/version/managed-by labels and
   component labels.
6. **README did not cover NodePort, PullSecret, helm test, or data refresh** — rewritten.

### Jenkins pipelines and scripts

1. **Images pushed without a Harbor project** —
   `${HARBOR_HOST}/gold-api` becomes `gold-api` at the registry root, which Harbor
   rejects. Added `HARBOR_PROJECT` and publish
   `${HARBOR_HOST}/${HARBOR_PROJECT}/gold-api`.
2. **`tools { git 'Default' }`** — required a Jenkins tool that does not exist by
   default. Removed; the agent provides Git.
3. **Hard-coded `agent { label 'docker' }`** — changed to `agent any` so the pipeline
   runs on any agent with the required binaries.
4. **Deploy pipeline omitted the runtime PVC and pull secret** — added
   `RUNTIME_CLAIM`, `IMAGE_PULL_SECRET`, and `HELM_EXTRA_ARGS`.
5. **Makefile `registry-login` failed when `DOCKER_CONFIG` was unset** — added a
   default (`$(HOME)/.docker`).
6. **Jenkins image plugin name** — the Workspace Cleanup artifact is `ws-cleanup`,
   not `workspace-cleanup`.
7. **Debian Jenkins image had no Docker CLI** — `docker.io` installed the daemon but
   not `/usr/bin/docker`; switched to the static Docker CLI binary.
8. **Jenkins URL unset** — CLI handshakes failed with HTTP 403; added
   `unclassified.location.url` to JCasC.
9. **Local Git checkout blocked** — added
   `-Dhudson.plugins.git.GitSCM.ALLOW_LOCAL_CHECKOUT=true`.
10. **Declarative parameters were not shell variables** — `NAMESPACE`, `RELEASE_NAME`,
    `RUNTIME_CLAIM`, `SERVICE_TYPE` and `DEPLOY_TIMEOUT` were added to `environment`.
11. **Project is not a standalone Git repository** — the local Jenkins validation used
    an exported repository at `/src/gold-prediction`. For production, point the job at
    the real Git remote instead of mounting a directory.

## Production notes

`Jenkinsfile.deploy` remains the Tanzu pipeline and expects a separate chart
repository. The local pipeline is intentionally separate because it builds images and
uses the in-repository chart. For a real cluster:

- Store `values-<environment>.yaml` with resources, replicas, ingress/TLS, and the real
  storage class.
- For NGINX Gateway Fabric or the NGINX Ingress Controller, see
  [`nginx-gateway.md`](nginx-gateway.md). Put the gateway/ingress values in the
  environment values file and pass it to the deploy pipeline with `HELM_VALUES`.
- Set resource requests/limits; the chart defaults to `{}`.
- Use immutable image tags or digests. The local pipeline prints the pushed image
  digests.
- Do not commit Harbor robot secrets or the Jenkins admin password.
- Use Gateway API (NGINX Gateway Fabric) or an Ingress instead of NodePort; see
  [`nginx-gateway.md`](nginx-gateway.md).
- If using `ReadWriteOnce` storage with more than one API replica, ensure all replicas
  can attach the volume, or use `ReadWriteMany`.
