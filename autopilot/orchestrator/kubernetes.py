"""Real Kubernetes orchestrator.

This performs genuine cluster operations through the Kubernetes API:

    cordon (patch node.spec.unschedulable)
      → checkpoint (annotate pod)
      → evict (Eviction API, respecting PodDisruptionBudgets)
      → reschedule (the k8s scheduler places the replacement pod)

Each GPU maps to a node labelled `autopilot.gpu/id=<n>`. On a single-box demo
the "nodes" are kind workers; on a real cluster they are real machines. The
code is identical either way — that is the point.

Bring a local cluster up with `scripts/kind-up.sh`.
"""

from __future__ import annotations

import logging
import time

from ..config import settings
from .base import Job, JobState, MigrationResult, Orchestrator

log = logging.getLogger(__name__)


class KubernetesOrchestrator(Orchestrator):
    def __init__(self, namespace: str | None = None, gpu_label: str | None = None):
        from kubernetes import client, config as kube_config

        self.namespace = namespace or settings.k8s_namespace
        self.gpu_label = gpu_label or settings.k8s_gpu_node_label

        try:
            kube_config.load_incluster_config()
            log.info("Kubernetes: in-cluster config")
        except Exception:  # noqa: BLE001 — falls back to kubeconfig off-cluster
            kube_config.load_kube_config()
            log.info("Kubernetes: kubeconfig")

        self.core = client.CoreV1Api()
        self.batch = client.BatchV1Api()
        self._client = client
        self._node_cache: dict[int, str] = {}
        self._failed: set[int] = set()
        self._refresh_nodes()

    @property
    def backend(self) -> str:
        return "kubernetes"

    # -- node ↔ gpu mapping ---------------------------------------------------

    def _refresh_nodes(self) -> dict[int, str]:
        """Map GPU id → node name via the `autopilot.gpu/id` label."""
        self._node_cache = {}
        try:
            for node in self.core.list_node(label_selector=self.gpu_label).items:
                raw = (node.metadata.labels or {}).get(self.gpu_label)
                if raw is not None:
                    self._node_cache[int(raw)] = node.metadata.name
        except Exception as exc:  # noqa: BLE001
            log.error("Failed to list nodes: %s", exc)
        return self._node_cache

    def _node_for(self, gpu_id: int) -> str | None:
        if gpu_id not in self._node_cache:
            self._refresh_nodes()
        return self._node_cache.get(gpu_id)

    # -- reads ----------------------------------------------------------------

    def jobs(self) -> list[Job]:
        out: list[Job] = []
        try:
            pods = self.core.list_namespaced_pod(
                self.namespace, label_selector="app=autopilot-workload"
            )
        except Exception as exc:  # noqa: BLE001
            log.error("Failed to list pods: %s", exc)
            return out

        node_to_gpu = {v: k for k, v in self._refresh_nodes().items()}
        for pod in pods.items:
            gpu_id = node_to_gpu.get(pod.spec.node_name, -1)
            phase = (pod.status.phase or "").lower()
            state = {
                "running": JobState.RUNNING,
                "pending": JobState.MIGRATING,
                "failed": JobState.FAILED,
            }.get(phase, JobState.RUNNING)

            started = pod.status.start_time.timestamp() if pod.status.start_time else time.time()
            annotations = pod.metadata.annotations or {}
            out.append(Job(
                job_id=pod.metadata.name,
                name=(pod.metadata.labels or {}).get("job-name", pod.metadata.name),
                gpu_id=gpu_id,
                state=state,
                started_at=started,
                migrations=int(annotations.get("autopilot.io/migrations", 0)),
            ))
        return out

    def job_on_gpu(self, gpu_id: int) -> Job | None:
        return next(
            (j for j in self.jobs()
             if j.gpu_id == gpu_id and j.state is not JobState.FAILED),
            None,
        )

    def mark_failed(self, gpu_id: int) -> None:
        """A GPU died. Take its node out of the schedulable pool.

        Without this, a GPU that telemetry reports as dead would still look
        healthy to Kubernetes (the kind/real node is still Ready) and could be
        chosen as the migration target for the *next* failure — i.e. we would
        move a job onto hardware we already know is gone.
        """
        self._failed.add(gpu_id)
        self.cordon(gpu_id)

    def healthy_gpus(self) -> list[int]:
        healthy: list[int] = []
        for gpu_id, node_name in self._refresh_nodes().items():
            if gpu_id in self._failed:
                continue
            try:
                node = self.core.read_node(node_name)
                if node.spec.unschedulable:
                    continue
                ready = any(
                    c.type == "Ready" and c.status == "True"
                    for c in (node.status.conditions or [])
                )
                if ready:
                    healthy.append(gpu_id)
            except Exception as exc:  # noqa: BLE001
                log.warning("Could not read node %s: %s", node_name, exc)
        return sorted(healthy)

    # -- actions --------------------------------------------------------------

    def cordon(self, gpu_id: int) -> bool:
        """Real cordon: patch `node.spec.unschedulable = true`."""
        node_name = self._node_for(gpu_id)
        if not node_name:
            log.error("No node mapped to GPU %d", gpu_id)
            return False
        try:
            self.core.patch_node(node_name, {"spec": {"unschedulable": True}})
            log.info("Cordoned node %s (GPU %d)", node_name, gpu_id)
            return True
        except Exception as exc:  # noqa: BLE001
            log.error("Cordon failed for %s: %s", node_name, exc)
            return False

    def uncordon(self, gpu_id: int) -> bool:
        node_name = self._node_for(gpu_id)
        if not node_name:
            return False
        try:
            self.core.patch_node(node_name, {"spec": {"unschedulable": False}})
            return True
        except Exception as exc:  # noqa: BLE001
            log.error("Uncordon failed for %s: %s", node_name, exc)
            return False

    def _checkpoint(self, pod_name: str) -> bool:
        """Annotate the pod with a checkpoint marker.

        A production build would signal the training process to flush its
        checkpoint; the annotation is the coordination point either way.
        """
        try:
            self.core.patch_namespaced_pod(
                pod_name, self.namespace,
                {"metadata": {"annotations": {
                    "autopilot.io/checkpoint-requested": str(int(time.time()))
                }}},
            )
            return True
        except Exception as exc:  # noqa: BLE001
            log.error("Checkpoint annotation failed for %s: %s", pod_name, exc)
            return False

    def _evict(self, pod_name: str) -> bool:
        """Real eviction via the Eviction API — respects PodDisruptionBudgets."""
        try:
            body = self._client.V1Eviction(
                metadata=self._client.V1ObjectMeta(
                    name=pod_name, namespace=self.namespace
                )
            )
            self.core.create_namespaced_pod_eviction(pod_name, self.namespace, body)
            log.info("Evicted pod %s", pod_name)
            return True
        except Exception as exc:  # noqa: BLE001
            log.error("Eviction failed for %s: %s", pod_name, exc)
            return False

    def _wait_for_reschedule(
        self, job_name: str, exclude_gpu: int, timeout: float = 45.0
    ) -> int | None:
        """Wait for *this* job's replacement pod to land on another GPU.

        Matching on job name matters: a cluster normally has other jobs already
        running elsewhere, and accepting any running pod would report success
        the instant we looked, without the evicted job having moved at all.
        """
        deadline = time.time() + timeout
        while time.time() < deadline:
            for job in self.jobs():
                if (job.name == job_name
                        and job.gpu_id != exclude_gpu
                        and job.gpu_id >= 0
                        and job.state is JobState.RUNNING):
                    return job.gpu_id
            time.sleep(1.0)
        return None

    def migrate(self, from_gpu: int, to_gpu: int | None = None) -> MigrationResult:
        started = time.time()
        steps: list[dict] = []

        def step(name: str, detail: str) -> None:
            steps.append({"step": name, "detail": detail, "at": time.time()})
            log.info("  [%s] %s", name, detail)

        node_name = self._node_for(from_gpu)
        if not node_name:
            return MigrationResult(
                success=False, job_id=None, from_gpu=from_gpu, to_gpu=None,
                duration_s=time.time() - started, steps=steps,
                error=f"no node mapped to GPU {from_gpu}",
            )

        job = self.job_on_gpu(from_gpu)

        if not self.cordon(from_gpu):
            return MigrationResult(
                success=False, job_id=job.job_id if job else None,
                from_gpu=from_gpu, to_gpu=None,
                duration_s=time.time() - started, steps=steps,
                error="cordon failed",
            )
        step("cordon", f"node {node_name} marked unschedulable")

        if job is None:
            return MigrationResult(
                success=True, job_id=None, from_gpu=from_gpu, to_gpu=None,
                duration_s=time.time() - started, steps=steps,
            )

        if self._checkpoint(job.job_id):
            step("checkpoint", f"checkpoint requested for {job.name}")

        if not self._evict(job.job_id):
            return MigrationResult(
                success=False, job_id=job.job_id, from_gpu=from_gpu, to_gpu=None,
                duration_s=time.time() - started, steps=steps,
                error="eviction failed",
            )
        step("evict", f"pod {job.job_id} evicted from {node_name}")

        landed = self._wait_for_reschedule(job_name=job.name, exclude_gpu=from_gpu)
        if landed is None:
            return MigrationResult(
                success=False, job_id=job.job_id, from_gpu=from_gpu, to_gpu=None,
                duration_s=time.time() - started, steps=steps,
                error="replacement pod did not reach Running within timeout",
            )

        step("schedule", f"replacement pod scheduled onto GPU {landed}")
        step("resume", f"{job.name} running on GPU {landed}")

        return MigrationResult(
            success=True, job_id=job.job_id, from_gpu=from_gpu, to_gpu=landed,
            duration_s=time.time() - started, steps=steps,
        )

    def submit_job(
        self, name: str, gpu_id: int, checkpoint_interval_s: float | None = None
    ) -> Job:
        """Create a Job that starts on `gpu_id` but can be rescheduled elsewhere.

        The placement uses *preferred* node affinity rather than a nodeSelector.
        A nodeSelector would pin the pod to one node permanently — and since we
        cordon that exact node before evicting, the replacement pod could only
        ever be scheduled back onto the cordoned node and would sit Pending
        forever. Preferred affinity starts it where we want while leaving the
        scheduler free to move it once that node becomes unschedulable.

        Creation is idempotent: a Job of the same name left over from a previous
        run is deleted and waited out first. Otherwise the create returns 409
        AlreadyExists, the caller logs a warning, and the cluster comes back
        from a reset with no jobs at all — which looks like everything working
        until you notice there is nothing left to migrate.
        """
        node_name = self._node_for(gpu_id)
        if not node_name:
            raise RuntimeError(f"no node mapped to GPU {gpu_id}")

        self._delete_job_and_wait(name)

        affinity = self._client.V1Affinity(
            node_affinity=self._client.V1NodeAffinity(
                # Must land on *some* GPU node…
                required_during_scheduling_ignored_during_execution=(
                    self._client.V1NodeSelector(
                        node_selector_terms=[self._client.V1NodeSelectorTerm(
                            match_expressions=[self._client.V1NodeSelectorRequirement(
                                key=self.gpu_label, operator="Exists",
                            )],
                        )],
                    )
                ),
                # …preferably this one, but not at the cost of staying Pending.
                preferred_during_scheduling_ignored_during_execution=[
                    self._client.V1PreferredSchedulingTerm(
                        weight=100,
                        preference=self._client.V1NodeSelectorTerm(
                            match_expressions=[self._client.V1NodeSelectorRequirement(
                                key=self.gpu_label, operator="In", values=[str(gpu_id)],
                            )],
                        ),
                    )
                ],
            )
        )

        manifest = self._client.V1Job(
            metadata=self._client.V1ObjectMeta(
                name=name, namespace=self.namespace,
                labels={"app": "autopilot-workload"},
            ),
            spec=self._client.V1JobSpec(
                backoff_limit=6,
                template=self._client.V1PodTemplateSpec(
                    metadata=self._client.V1ObjectMeta(
                        labels={"app": "autopilot-workload", "job-name": name}
                    ),
                    spec=self._client.V1PodSpec(
                        restart_policy="Never",
                        affinity=affinity,
                        containers=[self._client.V1Container(
                            name="trainer",
                            image="busybox:1.36",
                            command=["sh", "-c",
                                     "echo training…; while true; do sleep 5; done"],
                        )],
                    ),
                ),
            ),
        )
        self.batch.create_namespaced_job(self.namespace, manifest)
        log.info("Submitted job %s to node %s (GPU %d)", name, node_name, gpu_id)
        return Job(job_id=name, name=name, gpu_id=gpu_id,
                   checkpoint_interval_s=checkpoint_interval_s)

    def _delete_job_and_wait(self, name: str, timeout: float = 30.0) -> None:
        """Remove a Job of this name if it exists, and wait for it to be gone.

        Uses Background propagation deliberately. Foreground blocks the Job's
        own removal until every child pod has fully terminated — which takes
        longer than the grace period and left us re-creating into an object
        still marked "being deleted". Background drops the Job object
        immediately and reaps the pods afterwards, which is what we want: the
        name frees up right away.
        """
        try:
            self.batch.delete_namespaced_job(
                name, self.namespace, propagation_policy="Background"
            )
        except Exception as exc:  # noqa: BLE001
            if getattr(exc, "status", None) == 404:
                return  # nothing to clean up — the common case
            log.warning("Could not delete existing job %s: %s", name, exc)
            return

        deadline = time.time() + timeout
        while time.time() < deadline:
            try:
                self.batch.read_namespaced_job(name, self.namespace)
            except Exception as exc:  # noqa: BLE001
                if getattr(exc, "status", None) == 404:
                    return  # gone
                log.warning("Could not confirm deletion of %s: %s", name, exc)
                return
            time.sleep(0.4)

        log.warning("Job %s still present after %.0fs", name, timeout)

    def reset(self) -> None:
        """Uncordon every node and clear workload jobs.

        The per-job cleanup that makes re-seeding safe lives in `submit_job`,
        so a reset works even if this collection delete is still in flight.
        """
        self._failed.clear()
        for gpu_id in self._refresh_nodes():
            self.uncordon(gpu_id)

        try:
            self.batch.delete_collection_namespaced_job(
                self.namespace, label_selector="app=autopilot-workload",
                propagation_policy="Background",
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("Job cleanup failed: %s", exc)


def build_orchestrator(kind: str | None = None) -> Orchestrator:
    """Construct the configured orchestrator. Falls back loudly, never silently."""
    from .simulated import SimulatedOrchestrator

    kind = kind or settings.orchestrator
    if kind == "kubernetes":
        try:
            return KubernetesOrchestrator()
        except Exception as exc:  # noqa: BLE001
            log.error(
                "Kubernetes orchestrator unavailable (%s) — falling back to SIMULATED. "
                "The UI will show the simulated badge.", exc,
            )
            return SimulatedOrchestrator()
    return SimulatedOrchestrator()
