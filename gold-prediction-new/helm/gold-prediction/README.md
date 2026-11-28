# Gold prediction chart

This directory is self-contained: copy it into the separate chart repository, preserving its contents. Deploy both services as one Helm 3 release.

Before deployment, provision the existing PVC in the target namespace and populate it with `config.json`, `data/`, `artifacts/frozen/`, and `artifacts/serving_v2/`. The chart mounts these paths read-only and does not create or populate storage. Confirm that the storage access mode supports the desired rollout and replica configuration.

Set `runtime.existingClaim`, image repositories and tags, and optionally `imagePullSecrets` (for example `[{name: harbor-pull}]`) in a values file. Create the pull secret in the same namespace separately. Tune resources and probes for your environment. Services are internal ClusterIP; external routing is managed separately.

Run `helm lint ./gold-prediction` and `helm template gold-prediction ./gold-prediction` from the chart's parent directory. For deployment, supply the real images and use `helm upgrade --install`. The Jenkins CD job supplies the image values.

Existing deployments and services created outside Helm, including the manifests in the application repository, are not adopted automatically. Plan migration with the cluster owner before installation. The chart names resources using the Helm release name.
