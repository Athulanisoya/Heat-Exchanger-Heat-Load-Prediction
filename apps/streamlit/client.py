"""HTTP-only frontend boundary, also usable without Streamlit."""

import hashlib
import time
import httpx


class BackendError(RuntimeError):
    pass


class APIClient:
    def __init__(self, base_url, api_key, transport=None):
        self.base_url = base_url.rstrip("/")
        self.identity = hashlib.sha256((self.base_url + api_key).encode()).hexdigest()
        self.http = httpx.Client(
            base_url=self.base_url,
            headers={"X-API-Key": api_key},
            timeout=httpx.Timeout(15, connect=5),
            transport=transport,
        )

    def close(self):
        self.http.close()

    def request(self, method, path, **kwargs):
        try:
            response = self.http.request(method, path, **kwargs)
        except httpx.HTTPError as exc:
            raise BackendError(
                "Backend connection failed. Your inputs have been kept; retry shortly."
            ) from exc
        if response.status_code == 401:
            raise BackendError(
                "Backend credentials were rejected. Check the Streamlit API_KEY secret."
            )
        if response.status_code == 422:
            try:
                message = response.json()["error"].get("message", "Please check the sensor inputs.")
            except (ValueError, KeyError):
                message = "Please check the sensor inputs."
            raise BackendError(message)
        if response.status_code >= 400:
            raise BackendError("Backend is unavailable. Your inputs have been kept; retry shortly.")
        try:
            return response.json()
        except ValueError as exc:
            raise BackendError("Backend returned an invalid response.") from exc

    def wait_until_ready(self, budget=90, clock=time.monotonic, sleep=time.sleep):
        deadline = clock() + budget
        while clock() < deadline:
            remaining = deadline - clock()
            try:
                response = self.http.get(
                    "/health/ready", timeout=httpx.Timeout(min(10, remaining / 4))
                )
                if response.status_code == 200:
                    return response.json()
                if response.status_code not in (502, 503, 504):
                    raise BackendError("Backend readiness check failed.")
            except (httpx.HTTPError, ValueError):
                pass
            remaining = deadline - clock()
            if remaining > 0:
                sleep(min(2, remaining))
        raise BackendError("Backend did not become ready within 90 seconds. Please retry.")
