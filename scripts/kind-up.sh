#!/usr/bin/env bash
# Bring up a local Kubernetes cluster so Autopilot performs REAL cluster
# actions instead of simulated ones.
#
# Each worker node stands in for one GPU, labelled `autopilot.gpu/id=<n>`.
# On real hardware those labels sit on real GPU nodes and nothing else changes.
#
#   ./scripts/kind-up.sh          # 4 GPU nodes
#   ./scripts/kind-up.sh 2        # 2 GPU nodes
set -euo pipefail

GPU_COUNT="${1:-4}"
CLUSTER_NAME="${CLUSTER_NAME:-autopilot}"
NAMESPACE="${NAMESPACE:-autopilot}"

command -v docker >/dev/null || { echo "docker is required"; exit 1; }

if ! command -v kind >/dev/null; then
  echo "kind is not installed. Install it with:"
  echo "  go install sigs.k8s.io/kind@latest"
  echo "  # or: curl -Lo ./kind https://kind.sigs.k8s.io/dl/latest/kind-linux-amd64 && \\"
  echo "  #       chmod +x ./kind && sudo mv ./kind /usr/local/bin/kind"
  exit 1
fi

if ! command -v kubectl >/dev/null; then
  echo "kubectl is not installed. Install it with:"
  echo "  curl -LO https://dl.k8s.io/release/\$(curl -Ls https://dl.k8s.io/release/stable.txt)/bin/linux/amd64/kubectl"
  echo "  chmod +x kubectl && sudo mv kubectl /usr/local/bin/"
  exit 1
fi

echo "==> Creating kind cluster '${CLUSTER_NAME}' with ${GPU_COUNT} GPU nodes"

{
  echo "kind: Cluster"
  echo "apiVersion: kind.x-k8s.io/v1alpha4"
  echo "nodes:"
  echo "  - role: control-plane"
  for i in $(seq 0 $((GPU_COUNT - 1))); do
    echo "  - role: worker"
    echo "    labels:"
    echo "      autopilot.gpu/id: \"${i}\""
    echo "      autopilot.gpu/model: rtx-a4000"
  done
} > /tmp/autopilot-kind.yaml

kind delete cluster --name "${CLUSTER_NAME}" 2>/dev/null || true
kind create cluster --name "${CLUSTER_NAME}" --config /tmp/autopilot-kind.yaml --wait 120s

echo "==> Creating namespace '${NAMESPACE}'"
kubectl create namespace "${NAMESPACE}" --dry-run=client -o yaml | kubectl apply -f -

echo "==> Applying least-privilege RBAC for the controller"
kubectl apply -f - <<YAML
apiVersion: v1
kind: ServiceAccount
metadata:
  name: autopilot-controller
  namespace: ${NAMESPACE}
---
apiVersion: rbac.authorization.k8s.io/v1
kind: ClusterRole
metadata:
  name: autopilot-controller
rules:
  # Only what the heal loop actually needs — nothing more.
  - apiGroups: [""]
    resources: ["nodes"]
    verbs: ["get", "list", "watch", "patch"]
  - apiGroups: [""]
    resources: ["pods"]
    verbs: ["get", "list", "watch", "patch", "delete"]
  - apiGroups: [""]
    resources: ["pods/eviction"]
    verbs: ["create"]
  - apiGroups: ["batch"]
    resources: ["jobs"]
    verbs: ["get", "list", "watch", "create", "delete"]
---
apiVersion: rbac.authorization.k8s.io/v1
kind: ClusterRoleBinding
metadata:
  name: autopilot-controller
roleRef:
  apiGroup: rbac.authorization.k8s.io
  kind: ClusterRole
  name: autopilot-controller
subjects:
  - kind: ServiceAccount
    name: autopilot-controller
    namespace: ${NAMESPACE}
YAML

echo "==> Nodes"
kubectl get nodes -L autopilot.gpu/id

cat <<EOF

Cluster is up. Point Autopilot at it:

    export AUTOPILOT_ORCHESTRATOR=kubernetes
    export AUTOPILOT_GPU_COUNT=${GPU_COUNT}
    uvicorn autopilot.api.server:app --port 8000

Autopilot will now perform real cordon / evict / reschedule operations.
Watch them from another terminal:

    kubectl get pods -n ${NAMESPACE} -w
    kubectl get nodes -w

Tear down with:  kind delete cluster --name ${CLUSTER_NAME}
EOF
