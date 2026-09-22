import httpx
import pytest
from apps.streamlit.client import APIClient, BackendError


def test_cold_start_recovers():
    attempts = []

    def handler(request):
        attempts.append(request)
        return httpx.Response(503 if len(attempts) < 3 else 200, json={"status": "ready"})

    client = APIClient("http://test", "key", httpx.MockTransport(handler))
    assert client.wait_until_ready(sleep=lambda _: None)["status"] == "ready"
    assert len(attempts) == 3
    client.close()


def test_cold_start_budget():
    now = [0]

    def sleep(seconds):
        now[0] += seconds

    client = APIClient(
        "http://test", "key", httpx.MockTransport(lambda request: httpx.Response(503))
    )
    with pytest.raises(BackendError, match="90 seconds"):
        client.wait_until_ready(clock=lambda: now[0], sleep=sleep)
    assert now[0] == 90
    client.close()


@pytest.mark.parametrize(
    "status,match", [(401, "credentials"), (503, "unavailable"), (422, "sensor")]
)
def test_http_failures(status, match):
    client = APIClient(
        "http://test",
        "key",
        httpx.MockTransport(lambda request: httpx.Response(status, json={"error": {}})),
    )
    with pytest.raises(BackendError, match=match):
        client.request("GET", "/api/v1/catalog")
    client.close()


def test_timeout():
    def timeout(request):
        raise httpx.ReadTimeout("timeout")

    client = APIClient("http://test", "key", httpx.MockTransport(timeout))
    with pytest.raises(BackendError, match="inputs have been kept"):
        client.request("GET", "/api/v1/catalog")
    client.close()
