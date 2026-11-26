import json

from fastapi.testclient import TestClient


def _upload(client: TestClient, content: bytes, name: str = "guide.md") -> dict:
    response = client.post("/v1/documents", files={"file": (name, content, "text/markdown")})
    assert response.status_code == 202, response.text
    return response.json()


def test_health_endpoints(client: TestClient) -> None:
    assert client.get("/healthz").json() == {"status": "ok", "checks": {}}
    ready = client.get("/readyz")
    assert ready.status_code == 200
    assert ready.json()["checks"] == {"vector_store": True, "queue": True}


def test_metrics_endpoint_exposes_prometheus_format(client: TestClient) -> None:
    client.get("/healthz")
    body = client.get("/metrics").text
    assert "torchrag_http_requests_total" in body


def test_request_id_is_propagated(client: TestClient) -> None:
    response = client.get("/healthz", headers={"x-request-id": "abc123"})
    assert response.headers["x-request-id"] == "abc123"


def test_upload_query_and_delete_flow(client: TestClient, sample_doc: bytes) -> None:
    upload = _upload(client, sample_doc)
    assert upload["status"] == "finished"

    job = client.get(f"/v1/jobs/{upload['job_id']}").json()
    assert job["status"] == "finished"
    assert job["result"]["num_chunks"] > 0

    answer = client.post("/v1/query", json={"question": "What does the worker do?", "top_k": 3})
    assert answer.status_code == 200
    body = answer.json()
    assert body["model"] == "extractive-baseline"
    assert 1 <= len(body["sources"]) <= 3
    assert body["sources"][0]["document_id"] == upload["document_id"]
    assert "[1]" in body["answer"]

    deleted = client.delete(f"/v1/documents/{upload['document_id']}")
    assert deleted.status_code == 200
    assert deleted.json()["chunks_deleted"] == job["result"]["num_chunks"]
    assert client.delete(f"/v1/documents/{upload['document_id']}").status_code == 404


def test_query_without_documents(client: TestClient) -> None:
    body = client.post("/v1/query", json={"question": "anything?"}).json()
    assert body["sources"] == []
    assert "could not find" in body["answer"]


def test_streaming_query_emits_sse_events(client: TestClient, sample_doc: bytes) -> None:
    _upload(client, sample_doc)
    with client.stream(
        "POST", "/v1/query/stream", json={"question": "How are vectors stored?"}
    ) as r:
        assert r.headers["content-type"].startswith("text/event-stream")
        raw = "".join(r.iter_text())
    events = [block for block in raw.strip().split("\n\n") if block]
    types = [e.split("\n")[0].removeprefix("event: ") for e in events]
    assert types[0] == "sources"
    assert types[-1] == "done"
    assert "token" in types
    sources = json.loads(events[0].split("\n")[1].removeprefix("data: "))
    assert sources[0]["index"] == 1


def test_rejects_unsupported_file_type(client: TestClient) -> None:
    response = client.post(
        "/v1/documents", files={"file": ("x.exe", b"MZ", "application/x-msdownload")}
    )
    assert response.status_code == 415


def test_rejects_empty_file(client: TestClient) -> None:
    response = client.post("/v1/documents", files={"file": ("x.txt", b"", "text/plain")})
    assert response.status_code == 400


def test_filename_is_sanitized(client: TestClient) -> None:
    upload = _upload(client, b"Some useful text about Kubernetes.", name="../../evil name.txt")
    assert upload["filename"] == "evil_name.txt"


def test_failed_ingestion_is_reported(client: TestClient) -> None:
    upload = _upload(client, b"   ", name="blank.txt")
    assert upload["status"] == "failed"
    job = client.get(f"/v1/jobs/{upload['job_id']}").json()
    assert "no extractable text" in job["error"]


def test_unknown_job_returns_404(client: TestClient) -> None:
    assert client.get("/v1/jobs/does-not-exist").status_code == 404


def test_validation_error_on_empty_question(client: TestClient) -> None:
    assert client.post("/v1/query", json={"question": ""}).status_code == 422
