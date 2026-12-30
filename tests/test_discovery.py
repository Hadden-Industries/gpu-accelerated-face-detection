"""Check the package entry point without any installed profile or network."""

import socket
import subprocess
import sys

from gpu_accelerated_face_detection import open_session
from gpu_accelerated_face_detection.analysis import AnalyzeRequest


def test_first_import_is_offline():
    """Observe import before collection can populate the package cache."""
    probe = """
import sys

attempts = []
def refuse_network(event, args):
    if event.startswith("socket."):
        attempts.append(event)
        raise AssertionError(event)

sys.addaudithook(refuse_network)
assert "gpu_accelerated_face_detection" not in sys.modules
from gpu_accelerated_face_detection import open_session
assert open_session().describe().operations == ()
assert not attempts, attempts
print("offline import complete")
"""
    child = subprocess.run(
        [sys.executable, "-I", "-B", "-c", probe],
        capture_output=True, text=True, timeout=15,
    )
    assert child.returncode == 0, child.stderr
    assert child.stdout.strip() == "offline import complete"


def test_unconfigured_session_is_offline(monkeypatch):
    """No provider, executable model or remote setup is implied by installation."""
    attempts = []

    def refuse_network(*args):
        attempts.append(args)
        raise AssertionError("unexpected network activity")

    monkeypatch.setattr(socket, "socket", refuse_network)
    monkeypatch.setattr(socket, "getaddrinfo", refuse_network)
    session = open_session()
    description = session.describe()
    assert description.contract == "face-compute/1"
    assert description.providers == description.operations == ()
    assert description.weights == description.spaces == ()
    assert description.policy is None
    result = session.analyze(AnalyzeRequest(
        token="t", photo="B", profile="fixture-1", width=1, height=1, rgb=b"rgb",
    ))
    assert result.status == "unavailable"
    assert result.stage == "preflight"
    assert not hasattr(result, "observations")
    assert attempts == []
