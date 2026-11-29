# Jenkins CI/CD

## Production pipelines

Create three Pipeline-from-SCM jobs in Jenkins, configured for branch `main`:

| Job | Script path | Purpose |
|---|---|---|
| API build | `ci/jenkins/Jenkinsfile.api` | Build and push `gold-api` |
| Dashboard build | `ci/jenkins/Jenkinsfile.dashboard` | Build and push `gold-dashboard` |
| Deploy | `ci/jenkins/Jenkinsfile.deploy` | Deploy a published image pair with Helm (Tanzu) |

The agent must have Git, GNU Make, Docker daemon access, Helm 3, `kubectl`, and the
`kubectl-vsphere` plugin. The agent does not need a tool named `Default`; the
pipelines no longer declare `tools { git 'Default' }` and run on any agent.

Set these parameters on the build jobs:

- `HARBOR_HOST`: registry hostname and optional port, without a URL scheme.
- `HARBOR_PROJECT`: Harbor project that stores the images (default: `gold-prediction`).
- `HARBOR_CREDENTIALS_ID`: Jenkins username/password credential with push permission.

Images are published as `<host>/<project>/gold-api:<commit>` and
`<host>/<project>/gold-dashboard:<commit>`. The old pipelines omitted the project,
which makes Harbor reject the push (the project does not exist) or stores it under
the wrong project. Short commit tags can collide; verify Harbor tag policies.

The API image needs `config.json`, `data/`, `artifacts/frozen/` and
`artifacts/serving_v2/` mounted at runtime. The build pipelines do not deploy.

### Deploy pipeline

`Jenkinsfile.deploy` checks out the application repository, then checks out a separate
chart repository into `helm/`. Set `CHART_REPO`, `CHART_BRANCH`, `GIT_CREDS`,
`CHART_PATH`, `HARBOR_HOST`, `HARBOR_PROJECT`, `API_TAG`, `DASHBOARD_TAG`,
`RUNTIME_CLAIM` and `IMAGE_PULL_SECRET`.

It passes the runtime claim and pull secret into Helm, which the old pipeline omitted.
A failed `--atomic` install is removed; use the local pipeline when debugging a first
deployment.

## Local minikube validation

`ci/jenkins/Jenkinsfile.local` is a self-contained build-and-deploy pipeline for
minikube and Harbor. It uses the chart in this repository instead of a separate chart
repository, and it does not use Tanzu.

The local server setup, credentials, JCasC configuration and verification commands are
documented in [`docs/local_helm_jenkins_deployment.md`](../../docs/local_helm_jenkins_deployment.md).

Quick job list:

- `gold-api-build`
- `gold-dashboard-build`
- `gold-deploy-local` (build both, push, create pull secret, Helm install, verify,
  `helm test`, print access URLs)

`gold-deploy-local` accepts `HELM_VALUES` for an extra values file and `SERVICE_TYPE`.
To deploy the local gateway example:

```bash
java -jar jenkins-cli.jar -s http://localhost:8080 -auth admin:admin \
  build gold-deploy-local -f \
  -p HELM_VALUES=helm/gold-prediction/values-minikube-gateway.yaml \
  -p SERVICE_TYPE=ClusterIP
```
