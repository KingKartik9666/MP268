MP268 Container and Kubernetes Deployment Runbook

This guide documents how to run and verify the existing MP268 FastAPI service.
It complements the repository's existing Dockerfile and Kubernetes manifests;
it does not replace or modify them.

Prerequisites
- Docker Desktop / Docker Engine
- Python 3.11+ to run the smoke-test script
- kubectl configured for a cluster (Kubernetes steps only)
  
1. Build the image
Run from the repository root:

docker build -t mp268-api:1.0 

docker image inspect mp268-api:1.0


2. Run the container
   
docker run --rm --name mp268-api-local -p 8000:8000 mp268-api:1.0

Keep that terminal running. In a second terminal:

python scripts/container_smoke_test.py

For a different host/port:

python scripts/container_smoke_test.py --base-url http://127.0.0.1:9000

The script performs read-only GET requests to / and /health. It does not
submit predictions or require a model to be loaded. The root endpoint's
model_loaded field is checked for a boolean value, not required to be true.

Stop the foreground container with Ctrl+C. For a detached container:

docker stop mp268-api-local


3. Deploy the existing Kubernetes manifests
The repository already has k8s/deployment.yaml and k8s/service.yaml.
Build the image with the same tag used by the Deployment:

docker build -t mp268-api:1.0

For a local Minikube cluster, load the image:

minikube image load mp268-api:1.0

For a remote cluster, push the image to a registry accessible to its nodes
and update the image reference through the team's normal review process.
A local Docker image is not automatically available to remote Kubernetes nodes.

Apply the existing manifests:
kubectl apply -f k8s/deployment.yaml

kubectl apply -f k8s/service.yaml

kubectl rollout status deployment/mp268-api

If rollout fails, inspect:

kubectl get pods -l app=mp268-api

kubectl describe deployment mp268-api

kubectl logs deployment/mp268-api


4. Verify the Kubernetes Service

Forward local port 8000 to Service port 80:

kubectl port-forward service/mp268-svc 8000:80

Keep port-forwarding active and run in another terminal:

python scripts/container_smoke_test.py --base-url http://127.0.0.1:8000

Expected result: 2/2 checks passed.

Troubleshooting

Symptom                       -	Check

Docker build fails	           - Docker is running and requirements.txt exists

Container exits	                -Inspect docker logs mp268-api-local

Smoke test cannot connect      	-Confirm container or port-forward is still running

/health fails	                  -Inspect application startup logs

ImagePullBackOff	              -Ensure image tag is available to the cluster nodes

Rollout is stuck	              -Inspect pod events and logs with kubectl describe pod and kubectl logs



Scope
- Smoke test uses only Python's standard library.
- It checks HTTP availability, not prediction accuracy or model quality.
- It does not edit application source, Dockerfile, Kubernetes YAML, CI, or
  existing tests.
- Run only against an MP268 API instance you are authorized to test.
