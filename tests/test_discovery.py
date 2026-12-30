"""Check the package entry point without any installed profile or network."""

import socket

from gpu_accelerated_face_detection import open_session
from gpu_accelerated_face_detection.analysis import AnalyzeRequest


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
    assert not hasattr(result, "observations")
    assert attempts == []
