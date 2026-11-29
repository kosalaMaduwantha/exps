# Exposing the services through NGINX Gateway

The chart supports three exposure modes:

| Mode | Chart setting | Use when |
|---|---|---|
| Gateway API (recommended for NGINX Gateway Fabric) | `gateway.enabled=true` | The cluster has a `GatewayClass` and the NGINX Gateway Fabric controller |
| Ingress | `ingress.enabled=true` | The cluster has an `IngressClass` from the NGINX Ingress Controller |
| NodePort / ClusterIP only | both disabled (default) | Local minikube or port-forward access |

Do not enable both Gateway API and Ingress for the same hostnames.

## 1. Check what the cluster provides

```bash
# Gateway API CRDs and classes
kubectl get crd | grep gateway.networking.k8s.io
kubectl get gatewayclass
kubectl get gateway -A

# NGINX Gateway Fabric pods and data-plane service
kubectl get pods -A | grep -i nginx
kubectl get svc -A | grep -i nginx

# Ingress Controller, if present instead
kubectl get ingressclass
```

Interpretation:

- `gatewayclass` exists (usually named `nginx`) → use Gateway API below.
- Only `ingressclass` exists → use the Ingress option at the end.
- Neither exists → the controller is not installed; install NGINX Gateway Fabric or expose the
  services with NodePort/port-forward.

For NGINX Gateway Fabric the class is normally `nginx`:

```bash
kubectl get gatewayclass nginx -o yaml
```

## 2. Option A — reuse an existing Gateway (recommended)

Most clusters have a platform-managed Gateway. List them:

```bash
kubectl get gateway -A
kubectl -n <gateway-namespace> get gateway <gateway-name> -o yaml
```

Look at `spec.listeners[].name` and `allowedRoutes`.

Create `values-gateway.yaml`:

```yaml
gateway:
  enabled: true
  create: false
  name: nginx-gateway
  namespace: nginx-gateway
  sectionName: http          # listener name from the existing Gateway; omit to attach to all
  api:
    hostname: gold-api.example.com
    path: /
    pathType: PathPrefix
  dashboard:
    hostname: gold.example.com
    path: /
    pathType: PathPrefix

# Keep the internal Services private; the Gateway routes to them.
api:
  service:
    type: ClusterIP
dashboard:
  service:
    type: ClusterIP
```

Apply:

```bash
helm upgrade --install gold-prediction ./helm/gold-prediction \
  --namespace gold --create-namespace \
  -f values-local.yaml -f values-gateway.yaml \
  --wait --timeout 10m
```

This creates two `HTTPRoute` objects in the `gold` namespace. They reference the Gateway in
`nginx-gateway` through `parentRefs`.

### Cross-namespace attachment

A Route in `gold` can attach to a Gateway in `nginx-gateway` only if the Gateway listener
allows it:

```yaml
listeners:
  - name: http
    allowedRoutes:
      namespaces:
        from: All
        # or:
        # from: Selector
        # selector:
        #   matchLabels:
        #     kubernetes.io/metadata.name: gold
```

If the existing Gateway uses `from: Same`, either:

- install the release in the Gateway namespace, or
- ask the platform team to allow the `gold` namespace, or
- create your own Gateway (Option B).

No `ReferenceGrant` is needed for a Route in one namespace to reference a Gateway in another;
`ReferenceGrant` is only needed when `backendRefs` point to Services in another namespace.

## 3. Option B — create a Gateway with the chart

Use this when you own the Gateway and its address.

```yaml
gateway:
  enabled: true
  create: true
  name: gold-gateway
  namespace: ""              # defaults to the release namespace (gold)
  className: nginx           # value from `kubectl get gatewayclass`
  http:
    enabled: true
    port: 80
    hostname: ""             # empty accepts all hostnames
  https:
    enabled: true
    port: 443
    hostname: ""
    secretName: gold-tls     # Secret in the Gateway namespace
  allowedRoutes:
    namespaces:
      from: Same             # routes live in the same namespace as the Gateway
  api:
    hostname: gold-api.example.com
  dashboard:
    hostname: gold.example.com
```

Create the TLS secret in the **Gateway** namespace (here `gold`):

```bash
kubectl -n gold create secret tls gold-tls \
  --cert=fullchain.pem --key=privkey.pem
```

Apply:

```bash
helm upgrade --install gold-prediction ./helm/gold-prediction \
  --namespace gold --create-namespace \
  -f values-local.yaml -f values-gateway.yaml \
  --wait --timeout 10m
```

If you create the Gateway in a different namespace, set
`gateway.allowedRoutes.namespaces.from=All` (or a selector) so Routes in `gold` can attach.

### Static address

To request a specific address, set `gateway.addresses`:

```yaml
gateway:
  addresses:
    - type: IPAddress
      value: 203.0.113.10
```

Whether the address is honoured depends on the Gateway API implementation and the
infrastructure provider.

## 4. Point DNS at the Gateway

Find the address assigned to the Gateway:

```bash
kubectl -n gold get gateway gold-gateway -o wide
kubectl -n gold get gateway gold-gateway \
  -o jsonpath='{.status.addresses[*].value}'
```

For a shared Gateway, use its namespace/name. If the status has no address yet, inspect the
NGINX Gateway Fabric data-plane Service:

```bash
kubectl get svc -A | grep -i nginx
```

Create DNS records:

```text
gold-api.example.com   A   <gateway-address>
gold.example.com       A   <gateway-address>
```

If you use HTTPS with a wildcard certificate, the same address serves port 443.

## 5. Verify

Check that the routes were accepted:

```bash
kubectl -n gold get httproute
kubectl -n gold describe httproute gold-prediction-api
kubectl -n gold describe httproute gold-prediction-dashboard
```

Look for `Accepted=True` and `ResolvedRefs=True`, and the Gateway listener in
`status.parents`.

Test without DNS using `--resolve`:

```bash
GW_IP=$(kubectl -n gold get gateway gold-gateway -o jsonpath='{.status.addresses[0].value}')

curl --resolve gold-api.example.com:80:$GW_IP \
  http://gold-api.example.com/ready

curl --resolve gold.example.com:80:$GW_IP \
  http://gold.example.com/_stcore/health
```

Then open:

- `http://gold-api.example.com/docs`
- `http://gold.example.com/`

HTTPS:

```bash
curl --resolve gold.example.com:443:$GW_IP \
  https://gold.example.com/_stcore/health
```

The API and dashboard Services stay `ClusterIP`; only the Gateway is public.

## 6. Single hostname and path routing

The cleanest configuration is one hostname per service. If you must use one hostname:

```yaml
gateway:
  api:
    hostname: gold.example.com
    path: /api
    pathType: PathPrefix
    stripPrefix: true
  dashboard:
    hostname: gold.example.com
    path: /
```

`stripPrefix: true` adds a Gateway API `URLRewrite` filter that maps `/api/...` to `/...`
before forwarding to FastAPI.

Avoid serving the Streamlit dashboard under a path prefix unless you also configure
`--server.baseUrlPath` in the dashboard command. Route the dashboard at `/` or give it its
own hostname.

The chart refuses to render when the API and dashboard have the same hostname and the same
path, because the routes would conflict.

## 7. Option C — NGINX Ingress Controller

Use this only if `kubectl get ingressclass` shows `nginx` and there is no `GatewayClass`.

```yaml
ingress:
  enabled: true
  className: nginx
  annotations: {}
  tls:
    enabled: true
    secretName: gold-tls
  api:
    hostname: gold-api.example.com
    path: /
    pathType: Prefix
  dashboard:
    hostname: gold.example.com
    path: /
    pathType: Prefix

api:
  service:
    type: ClusterIP
dashboard:
  service:
    type: ClusterIP
```

Create the TLS secret in the application namespace for the Ingress:

```bash
kubectl -n gold create secret tls gold-tls \
  --cert=fullchain.pem --key=privkey.pem
```

Apply with `-f values-local.yaml -f values-ingress.yaml`, then:

```bash
kubectl -n gold get ingress
kubectl -n gold describe ingress gold-prediction-ingress
```

## Values reference

| Value | Default | Meaning |
|---|---|---|
| `gateway.enabled` | `false` | Render Gateway API resources |
| `gateway.create` | `false` | Create the Gateway; `false` reuses an existing one |
| `gateway.name` | `gold-gateway` | Gateway name |
| `gateway.namespace` | release namespace | Gateway namespace |
| `gateway.className` | `nginx` | `GatewayClass` name |
| `gateway.sectionName` | `""` | Listener name for `parentRefs` |
| `gateway.addresses` | `[]` | Requested Gateway addresses |
| `gateway.http.enabled/port/hostname` | `true/80/""` | HTTP listener when creating |
| `gateway.https.enabled/port/secretName` | `false/443/""` | HTTPS listener when creating |
| `gateway.allowedRoutes` | `from: Same` | Which namespaces may attach Routes |
| `gateway.api.*` / `gateway.dashboard.*` | example hostnames | Route hostname, path, path type, strip prefix |
| `ingress.enabled` | `false` | Render an Ingress instead |
| `ingress.className` | `nginx` | `IngressClass` name |
| `ingress.tls.*` | disabled | TLS secret in the application namespace |
| `ingress.api.*` / `ingress.dashboard.*` | example hostnames | Ingress host and path |

## Troubleshooting

| Symptom | Check |
|---|---|
| `HTTPRoute` not `Accepted` | `kubectl describe httproute`; confirm `parentRefs.name/namespace` and listener `sectionName` |
| Route rejected across namespaces | Gateway listener `allowedRoutes.namespaces` must allow `gold` |
| 404 from the Gateway | Hostname in the request must match `HTTPRoute.spec.hostnames`; test with `curl --resolve` |
| 503 from the Gateway | Backend Service name/port wrong, or no ready endpoints: `kubectl -n gold get endpoints` |
| TLS error | Secret must be in the Gateway namespace, not the app namespace, when the chart creates the Gateway |
| Gateway has no address | NGINX Gateway Fabric data-plane Service may still be provisioning a LoadBalancer |
| Ingress rendered but nothing happens | The cluster has no Ingress controller, or you need the Gateway API mode instead |
