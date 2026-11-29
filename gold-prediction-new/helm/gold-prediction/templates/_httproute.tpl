{{/*
Render one Gateway API HTTPRoute.

Expected dictionary keys:
  root     - the root Helm context
  service  - Service name and route name
  cfg      - gateway.api or gateway.dashboard values
  port     - backend Service port
*/}}
{{- define "gold.httpRoute" -}}
{{- $root := .root -}}
{{- $service := .service -}}
{{- $cfg := .cfg -}}
{{- $port := .port -}}
apiVersion: {{ $root.Values.gateway.apiVersion }}
kind: HTTPRoute
metadata:
  name: {{ $service }}
  labels:
    {{- include "gold.labels" $root | nindent 4 }}
    app.kubernetes.io/component: route
spec:
  parentRefs:
    - name: {{ required "gateway.name is required when gateway.enabled=true" $root.Values.gateway.name }}
      namespace: {{ $root.Values.gateway.namespace | default $root.Release.Namespace }}
      {{- with $root.Values.gateway.sectionName }}
      sectionName: {{ . }}
      {{- end }}
  {{- with $cfg.hostname }}
  hostnames:
    - {{ . | quote }}
  {{- end }}
  rules:
    - matches:
        - path:
            type: {{ $cfg.pathType | default "PathPrefix" }}
            value: {{ $cfg.path | default "/" }}
      {{- if $cfg.stripPrefix }}
      filters:
        - type: URLRewrite
          urlRewrite:
            path:
              type: ReplacePrefixMatch
              replacePrefixMatch: /
      {{- end }}
      backendRefs:
        - name: {{ $service }}
          port: {{ $port }}
{{- end -}}
