# Jenkins deployment

Create a Pipeline from SCM job for the application repository on main with script path `ci/jenkins/Jenkinsfile.deploy`. Configure the app repository checkout credential in the job. The chart must first be copied to its separate Git repository; set CHART_REPO, CHART_BRANCH, GIT_CREDS and the relative CHART_PATH accordingly. The chart checkout commit is logged.

A Linux agent labelled docker needs Git tool Default, GNU Make, Helm 3, kubectl and the kubectl-vsphere plugin, network access to both Git repositories and the cluster, and a trusted supervisor CA. Jenkins needs Workspace Cleanup and Credentials Binding plugins. Store the Tanzu username/password as a Jenkins credential (default ID vsphere-login). Configure supervisor, cluster and namespace parameters and appropriate cluster RBAC.

Set HARBOR_HOST and the two previously published image tags. Provide an already-populated gold-runtime PVC and, for private images, an image pull secret in the application namespace. Configure the claim and imagePullSecrets in the chart repository's values.yaml before deployment. The job checks out the configured chart branch and deploys exactly those values plus its image overrides; commit environment-specific values to that branch.

The job deploys manually with Helm 3 atomic upgrade/install, waits for readiness, and checks both rollouts. A failed upgrade is rolled back by Helm; an initial atomic install failure removes the release. Do not use this job to adopt existing unmanaged resources without a migration plan.
