from services.jobs import JobService, JobStatus


class FakeClient:
    def __init__(self, history):
        self.history = history
        self.posted = []
        self.interrupted = False
        self.deleted = []

    def post_prompt(self, graph, client_id=None, extra_data=None, front=False):
        self.posted.append(graph)
        return "pid"

    def get_history(self, prompt_id=None):
        return self.history

    def delete_queue_item(self, prompt_id):
        self.deleted.append(prompt_id)

    def interrupt(self):
        self.interrupted = True


def test_job_success():
    client = FakeClient(
        {
            "pid": {
                "outputs": {"7": {"images": [{"filename": "a.png", "subfolder": "", "type": "output"}]}},
                "status": {"status_str": "success", "completed": True, "messages": [["execution_success", {}]]},
            }
        }
    )
    service = JobService(client)
    job = service.run_sync({"1": {"class_type": "Test", "inputs": {}}}, poll_interval=0)
    assert job.status == JobStatus.SUCCEEDED
    assert "7" in job.outputs
    assert client.posted


def test_job_error():
    client = FakeClient(
        {
            "pid": {
                "outputs": {},
                "status": {
                    "status_str": "error",
                    "completed": False,
                    "messages": [["execution_error", {"exception_message": "OOM"}]],
                },
            }
        }
    )
    service = JobService(client)
    job = service.run_sync({"1": {"class_type": "Test", "inputs": {}}}, poll_interval=0)
    assert job.status == JobStatus.FAILED
    assert "OOM" in job.error


def test_cancel_running():
    client = FakeClient({})
    service = JobService(client)
    job = service.submit({"1": {"class_type": "Test", "inputs": {}}})
    service.cancel(job)
    assert client.interrupted
