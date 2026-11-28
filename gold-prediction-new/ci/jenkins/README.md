# Jenkins image builds

Create two Pipeline from SCM jobs using this repository, configured for branch `main`. Set the script path to `ci/jenkins/Jenkinsfile.api` or `ci/jenkins/Jenkinsfile.dashboard`. Configure Git checkout credentials if needed.

Use a Linux agent labelled `docker` with a Jenkins Git tool named Default, GNU Make, Docker daemon access, and network access to Git and Harbor. Install the Workspace Cleanup and Credentials Binding plugins. Create a Jenkins username/password credential with Harbor push permission.

Set the job parameters:

- `HARBOR_HOST`: registry hostname and optional port, without a URL scheme (default: pr-harbour.pabc.int).
- `HARBOR_CREDENTIALS_ID`: Jenkins username/password credential ID (default: harbor-user).

Each job publishes `<host>/gold-api:<commit>` or `<host>/gold-dashboard:<commit>`, using the short checked-out Git commit, matching the DevOps example. Short commit IDs can collide; verify tag uniqueness and Harbor tag policies. An isolated temporary Docker configuration is removed after the build. Harbor immutable-tag policies may reject repeat pushes of the same commit.

The API image requires configuration, data, and model artifacts separately at runtime, as shown in `compose.yaml`. These pipelines do not deploy.

The DevOps example also includes Tanzu and Helm deployment stages. These build pipelines do not include them; deployment requires a separate CD pipeline and application-specific settings. Checkout precedes Harbor login because the Makefile is in this repository.
