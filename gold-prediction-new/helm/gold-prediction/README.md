# Gold prediction chart

Deploys the v2 frozen-model API and Streamlit dashboard as one Helm 3 release.

## Runtime prerequisites

The chart does **not** create or populate storage. Before installing, provision a
PVC in the target namespace and populate it with a consistent runtime bundle:

- `config.json`
- `data/intermediate/`
- `data/processed/`
- `artifacts/frozen/`
- `artifacts/serving_v2/`

The API mounts the claim read-only at `/app/config.json`, `/app/data`,
`/app/artifacts/frozen` and `/app/artifacts/serving_v2`. Files must be readable by
UID `10001` (the image user).

`k8s/storage.yaml` creates a 2 GiB `ReadWriteOnce` claim named `gold-runtime`.
`docs/container_deployment.md` shows how to populate it with a loader pod.

## Values

| Value | Default | Notes |
|---|---|---|
| `api.image.repository` / `tag` | `gold-api:local` | Set from your registry |
| `dashboard.image.repository` / `tag` | `gold-dashboard:local` | Set from your registry |
| `api.replicas` / `dashboard.replicas` | `1` | |
| `api.service.type` | `ClusterIP` | `NodePort` exposes it locally |
| `api.service.port` | `8000` | |
| `api.service.nodePort` | `null` | Optional fixed NodePort |
| `dashboard.service.type` | `ClusterIP` | `NodePort` exposes it locally |
| `dashboard.service.port` | `8501` | |
| `dashboard.service.nodePort` | `null` | Optional fixed NodePort |
| `dashboard.waitForApi.enabled` | `true` | Init container waits for API `/ready` |
| `dashboard.waitForApi.timeoutSeconds` | `600` | |
| `runtime.existingClaim` | `gold-runtime` | Required; the chart does not create it |
| `imagePullSecrets` | `[]` | For a private registry, e.g. `[{name: harbor-pull}]` |
| `api.resources` / `dashboard.resources` | `{}` | Set requests/limits for real clusters |
| `gateway.enabled` | `false` | Render Gateway API `Gateway`/`HTTPRoute` resources |
| `gateway.create` | `false` | Create a Gateway, or reuse an existing one |
| `gateway.name` / `namespace` / `className` | `gold-gateway` / release ns / `nginx` | Gateway identity and class |
| `gateway.api` / `gateway.dashboard` | example hostnames | Route hostname, path, path type |
| `ingress.enabled` | `false` | Render an Ingress instead of Gateway API |

The API and dashboard probes use `/health`, `/ready` and `/_stcore/health`.

## Install

```bash
helm lint ./gold-prediction
helm upgrade --install gold-prediction ./gold-prediction \
  --namespace gold --create-namespace \
  --set-string api.image.repository=registry.example.com/gold-prediction/gold-api \
  --set-string api.image.tag=1.0.0 \
  --set-string dashboard.image.repository=registry.example.com/gold-prediction/gold-dashboard \
  --set-string dashboard.image.tag=1.0.0 \
  --set runtime.existingClaim=gold-runtime \
  --set 'imagePullSecrets[0].name=harbor-pull' \
  --wait --timeout 10m
```

For a private registry, create the pull secret in the same namespace first:

```bash
kubectl -n gold create secret docker-registry harbor-pull \
  --docker-server=registry.example.com \
  --docker-username='robot$project+puller' \
  --docker-password='<token>'
```

## Verify

```bash
helm test gold-prediction -n gold --timeout 5m
kubectl -n gold rollout status deploy/gold-prediction-api
kubectl -n gold rollout status deploy/gold-prediction-dashboard
```

The Helm test pod checks `GET /ready` on the API and `GET /_stcore/health` on
the dashboard from inside the cluster. It uses the dashboard image, so it also
verifies the pull secret.

## Expose through NGINX

For NGINX Gateway Fabric, enable Gateway API mode:

```yaml
gateway:
  enabled: true
  create: false
  name: nginx-gateway
  namespace: nginx-gateway
  sectionName: http
  api:
    hostname: gold-api.example.com
  dashboard:
    hostname: gold.example.com
```

For a local minikube/Gateway Fabric test, use the committed example:

```bash
helm upgrade --install gold-prediction ./gold-prediction -n gold \
  -f values-local.yaml \
  -f gold-prediction/values-minikube-gateway.yaml
```

For an NGINX Ingress Controller, set `ingress.enabled=true` instead. See
[`docs/nginx-gateway.md`](../../docs/nginx-gateway.md) for existing-gateway,
cross-namespace, TLS, DNS, local validation, and troubleshooting instructions.

## Access

With `NodePort` services:

```bash
kubectl -n gold get svc
NODE_IP=$(kubectl get nodes -o jsonpath='{.items[0].status.addresses[?(@.type=="InternalIP")].address}')
# API:       http://$NODE_IP:<api-node-port>/docs
# Dashboard: http://$NODE_IP:<dashboard-node-port>/
```

On minikube, `minikube service gold-prediction-dashboard -n gold --url` also
works. With `ClusterIP`, port-forward instead:

```bash
kubectl -n gold port-forward svc/gold-prediction-api 8000:8000
kubectl -n gold port-forward svc/gold-prediction-dashboard 8501:8501
```

## Updating runtime data

Because the bundle is mounted with `subPath`, replacing PVC contents does not update
a running pod:

```bash
kubectl -n gold rollout restart deploy/gold-prediction-api
```

Stop or scale the API to zero before replacing the bundle so a reader never sees a
partial update. The claim is `ReadWriteOnce`, so multiple API replicas are only safe
when the volume can attach to every scheduled node.
