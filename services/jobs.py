from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import time
from typing import Any, Callable

from engine.client import EngineClient, EngineError


class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class Job:
    id: str
    graph: dict[str, dict]
    prompt_id: str | None = None
    status: JobStatus = JobStatus.PENDING
    outputs: dict = field(default_factory=dict)
    error: str | None = None
    extra_data: dict = field(default_factory=dict)


class JobService:
    def __init__(self, client: EngineClient):
        self.client = client
        self.jobs: dict[str, Job] = {}

    def submit(self, graph: dict[str, dict], extra_data: dict | None = None) -> Job:
        prompt_id = self.client.post_prompt(graph, extra_data=extra_data or {})
        job = Job(id=prompt_id, graph=graph, prompt_id=prompt_id, status=JobStatus.RUNNING, extra_data=extra_data or {})
        self.jobs[prompt_id] = job
        return job

    def cancel(self, job: Job) -> None:
        if job.status == JobStatus.PENDING and job.prompt_id:
            self.client.delete_queue_item(job.prompt_id)
            job.status = JobStatus.CANCELLED
        elif job.status == JobStatus.RUNNING and job.prompt_id:
            self.client.interrupt()
        else:
            return

    def refresh(self, job: Job) -> Job:
        if not job.prompt_id or job.status in (JobStatus.SUCCEEDED, JobStatus.FAILED, JobStatus.CANCELLED):
            return job
        history = self.client.get_history(job.prompt_id)
        entry = history.get(job.prompt_id)
        if entry is None:
            return job
        status = entry.get("status") or {}
        messages = status.get("messages") or []
        for message in messages:
            if isinstance(message, (list, tuple)) and len(message) == 2:
                event, payload = message
                if event == "execution_error":
                    job.status = JobStatus.FAILED
                    job.error = str(payload.get("exception_message", "execution error"))
                    return job
                if event == "execution_interrupted":
                    job.status = JobStatus.CANCELLED
                    return job
                if event == "execution_success":
                    job.outputs = entry.get("outputs") or {}
                    job.status = JobStatus.SUCCEEDED
                    return job
        if status.get("status_str") == "success" or status.get("completed"):
            job.outputs = entry.get("outputs") or {}
            job.status = JobStatus.SUCCEEDED
        elif status.get("status_str") == "error":
            job.status = JobStatus.FAILED
            job.error = "execution failed"
        return job

    def run(
        self,
        job: Job,
        *,
        timeout: float = 3600.0,
        poll_interval: float = 0.25,
        on_update: Callable[[Job], None] | None = None,
    ) -> Job:
        deadline = time.monotonic() + timeout
        try:
            while job.status in (JobStatus.PENDING, JobStatus.RUNNING):
                self.refresh(job)
                if on_update:
                    on_update(job)
                if job.status in (JobStatus.PENDING, JobStatus.RUNNING):
                    if time.monotonic() >= deadline:
                        raise TimeoutError(f"Job {job.id} timed out")
                    time.sleep(poll_interval)
        except EngineError as exc:
            job.status = JobStatus.FAILED
            job.error = str(exc)
        return job

    def run_sync(self, graph: dict[str, dict], extra_data: dict | None = None, **kwargs: Any) -> Job:
        return self.run(self.submit(graph, extra_data), **kwargs)
