# Container deployment

The Dockerfiles serve the v2 frozen LSTM stack on Linux CPU containers. They do not train, preprocess or publish models. Supply a consistent runtime bundle with:

- `config.json`
- `data/intermediate/`: all nine CSVs matching the source manifest
- `data/processed/`: panel, features, folds, configuration snapshot and manifest
- `artifacts/frozen/lstm/`: active pointer and referenced complete model version
- `artifacts/serving_v2/`: published snapshots (may be empty)

Run `python scripts/preprocess_data.py` after changing intermediate inputs. The API refuses stale intermediate/processed/config combinations. Model data staleness is reported separately; retrain when the model should use new data. Files mounted into containers must be readable by UID 10001.

## Local Docker Compose

From the repository root, with the paths above present:

```bash
docker compose up --build -d
docker compose ps
```

Open http://localhost:8501 for the dashboard and http://localhost:8000/docs for the API. The dashboard waits until API readiness succeeds. Check the backend:

```bash
curl http://localhost:8000/health
curl http://localhost:8000/ready
curl http://localhost:8000/models
curl http://localhost:8000/models/lstm/snapshots
curl -X POST http://localhost:8000/models/lstm/forecast -H "Content-Type: application/json" -d '{}'
```

If readiness fails, check `docker compose logs api`; inputs are read-only. Stop the stack with `docker compose down`.

## Kubernetes

Build both images from the repository root:

```bash
docker build -f Dockerfile.api -t gold-api:local .
docker build -f Dockerfile.dashboard -t gold-dashboard:local .
```

For a remote cluster, tag and push the images to a cluster-accessible registry, then replace image references in `k8s/api.yaml` and `k8s/dashboard.yaml`. For a local cluster, load `gold-api:local` and `gold-dashboard:local` into its container runtime. The PVC needs a default StorageClass supporting ReadWriteOnce, or set the appropriate storage class in `k8s/storage.yaml`.

Provision and populate the volume before starting the deployments. Run these commands from the repository root in a shell that supports single quotes:

```bash
kubectl apply -f k8s/storage.yaml
kubectl run gold-runtime-loader --image=busybox:1.36 --restart=Never --overrides='{"spec":{"containers":[{"name":"loader","image":"busybox:1.36","command":["sh","-c","sleep 3600"],"volumeMounts":[{"name":"runtime","mountPath":"/runtime"}]}],"volumes":[{"name":"runtime","persistentVolumeClaim":{"claimName":"gold-runtime"}}]}}'
kubectl wait --for=condition=Ready pod/gold-runtime-loader --timeout=120s
kubectl exec gold-runtime-loader -- mkdir -p /runtime/data/intermediate /runtime/data/processed /runtime/artifacts/frozen /runtime/artifacts/serving_v2
kubectl cp config.json gold-runtime-loader:/runtime/config.json
kubectl cp data/intermediate/. gold-runtime-loader:/runtime/data/intermediate
kubectl cp data/processed/. gold-runtime-loader:/runtime/data/processed
kubectl cp artifacts/frozen/. gold-runtime-loader:/runtime/artifacts/frozen
kubectl cp artifacts/serving_v2/. gold-runtime-loader:/runtime/artifacts/serving_v2
kubectl delete pod gold-runtime-loader --wait=true
kubectl apply -k k8s/
kubectl rollout status deployment/gold-api
kubectl rollout status deployment/gold-dashboard
kubectl port-forward service/gold-dashboard 8501:8501
```

Open http://localhost:8501. In another terminal, port-forward `service/gold-api 8000:8000` and run the API checks above. BusyBox supplies tar for `kubectl cp`. Delete the loader before starting the API so ReadWriteOnce storage can attach to the API node.

For updates, stop or scale the API to zero, replace the whole bundle with a consistent new copy, remove the loader, and restart the API. Do not update live mounts: reads can see a partial update and Kubernetes subPath file mounts may retain old inodes. Make backup and rollback copies before replacement.

The API uses `/health` for liveness and `/ready` for model/data readiness. The dashboard uses `/_stcore/health`. Services are internal ClusterIP services; configure ingress, TLS, authentication and registry access for your cluster.
