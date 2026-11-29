.PHONY: registry-login image-build image-tag image-push

DOCKER_CONFIG ?= $(HOME)/.docker
HELM_VALUES ?=
HELM_EXTRA_ARGS ?=

registry-login:
	@mkdir -p "$(DOCKER_CONFIG)"
	@printf '%s' "$$HARBOR_PASS" | docker login "$$HARBOR_HOST" --username "$$HARBOR_USER" --password-stdin

image-build:
	docker build -f "$$DOCKERFILE" -t "$$LOCAL_IMAGE" .

image-tag:
	docker tag "$$LOCAL_IMAGE" "$$REMOTE_IMAGE"

image-push:
	docker push "$$REMOTE_IMAGE"

.PHONY: tanzu-login helm-lint helm-render helm-deploy helm-verify

tanzu-login:
	@mkdir -p "$$(dirname "$$KUBECONFIG")"
	@KUBECTL_VSPHERE_PASSWORD="$$VSPHERE_PASS" kubectl vsphere login --server="$$SUPERVISOR" --vsphere-username="$$VSPHERE_USER" --tanzu-kubernetes-cluster-name="$$CLUSTER_NAME" --tanzu-kubernetes-cluster-namespace="$$CLUSTER_NAMESPACE"
	kubectl config current-context
	kubectl config view --minify
	kubectl get pods -n "$$NAMESPACE"

helm-lint:
	helm lint "$$CHART_DIR" $(if $(HELM_VALUES),-f $(HELM_VALUES)) $(HELM_EXTRA_ARGS) --set-string "api.image.repository=$$API_IMAGE" --set-string "api.image.tag=$$API_TAG" --set-string "dashboard.image.repository=$$DASHBOARD_IMAGE" --set-string "dashboard.image.tag=$$DASHBOARD_TAG"

helm-render:
	helm template "$$RELEASE_NAME" "$$CHART_DIR" --namespace "$$NAMESPACE" $(if $(HELM_VALUES),-f $(HELM_VALUES)) $(HELM_EXTRA_ARGS) --set-string "api.image.repository=$$API_IMAGE" --set-string "api.image.tag=$$API_TAG" --set-string "dashboard.image.repository=$$DASHBOARD_IMAGE" --set-string "dashboard.image.tag=$$DASHBOARD_TAG"

helm-deploy:
	helm upgrade --install "$$RELEASE_NAME" "$$CHART_DIR" --namespace "$$NAMESPACE" --atomic --timeout "$$DEPLOY_TIMEOUT" $(if $(HELM_VALUES),-f $(HELM_VALUES)) $(HELM_EXTRA_ARGS) --set-string "api.image.repository=$$API_IMAGE" --set-string "api.image.tag=$$API_TAG" --set-string "dashboard.image.repository=$$DASHBOARD_IMAGE" --set-string "dashboard.image.tag=$$DASHBOARD_TAG"

helm-verify:
	kubectl rollout status "deployment/$$RELEASE_NAME-api" -n "$$NAMESPACE" --timeout="$$DEPLOY_TIMEOUT"
	kubectl rollout status "deployment/$$RELEASE_NAME-dashboard" -n "$$NAMESPACE" --timeout="$$DEPLOY_TIMEOUT"
	kubectl get pods,services -n "$$NAMESPACE"
