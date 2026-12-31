"""Check the package resources and exercise the offline consumer entry point."""

import subprocess
import sys
from dataclasses import replace
from hashlib import sha256
from importlib.resources import files

import pytest

import gpu_accelerated_face_detection as package
from gpu_accelerated_face_detection import examples, gallery


def test_typed_contract_and_examples_are_package_resources():
    root = files(package)
    assert root.joinpath("py.typed").is_file()
    spec = root.joinpath("face-compute-1.md")
    assert spec.is_file()
    assert package.open_session().describe().contract in spec.read_text(encoding="utf-8")
    assert root.joinpath("examples.py").is_file()


def test_optional_cuda_lock_matches_verified_wheel_set():
    """Keep the offline install input byte-identical to the validated deployment lock."""
    lock = files(package).joinpath("cuda-win-amd64-cp315.txt")
    assert sha256(lock.read_bytes()).hexdigest() == (
        "f41128c0e522f6fe68aa977e583656c715cbf5d5c9f6bd6ba61f3cb1201ca88d"
    )


def test_examples_work_with_assertions_disabled():
    run = subprocess.run(
        [sys.executable, "-I", "-B", "-O", "-m", "gpu_accelerated_face_detection.examples"],
        capture_output=True, text=True, check=True,
    )
    assert run.stdout.splitlines() == ["C1-C4 synthetic checks passed (CPU only)"]
    assert run.stderr == ""


def test_examples_refuse_a_dropped_hit(monkeypatch, capsys):
    """A successful status alone cannot establish C2."""
    session = package.open_gallery_reference

    def corrupted(**options):
        provider = session(**options)
        rank = provider.rank

        def drop_hit(request):
            result = rank(request)
            if isinstance(result, gallery.Ranking):
                return replace(result, hits=result.hits[1:])
            return result

        provider.rank = drop_hit
        return provider

    monkeypatch.setattr(package, "open_gallery_reference", corrupted)
    with pytest.raises(RuntimeError, match="C2"):
        examples._main()
    assert capsys.readouterr().out == ""
