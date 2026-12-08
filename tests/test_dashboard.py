"""Smoke test: every dashboard page renders against the seeded database without an exception.

The workbench page calls the API over HTTP, so the API runs as a subprocess on a free port.
"""
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = ["workbench", "accuracy", "ranker", "crm"]


def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


@pytest.fixture(scope="module")
def api_url(seeded):
    port = _free_port()
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / "src"), str(ROOT)]))
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "avm.api:app", "--port", str(port)], cwd=ROOT, env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    url = f"http://127.0.0.1:{port}"
    for _ in range(100):
        try:
            if httpx.get(url + "/health", timeout=1).status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(0.2)
    yield url
    proc.terminate()
    proc.wait(timeout=10)


@pytest.mark.parametrize("page", PAGES)
def test_page_renders(page, api_url, monkeypatch):
    from streamlit.testing.v1 import AppTest
    import common
    monkeypatch.setattr(common, "API", api_url)
    at = AppTest.from_file(str(ROOT / "dashboard" / "views" / f"{page}.py"), default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    assert len(at.title) == 1
    assert len(at.metric) >= 4
