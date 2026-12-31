# GPU-accelerated face detection and identity grouping

This development build provides a local CPU reference for ranking supplied
face vectors and proposing groups. Detection, recognition and GPU search
are disabled. It includes no trained weights or calibrated matching policy.

## Run the synthetic checks

Use a fresh Windows x64 CPython 3.15.3 environment. With the verified wheel
in the current directory and uv available, install the unchanged file offline.

```powershell
uv pip install --offline --no-deps .\gpu_accelerated_face_detection-0.1.0.dev0-py3-none-any.whl
python -I -B -m gpu_accelerated_face_detection.examples
```

The base package has no runtime dependencies. The optional `reference` extra
adds numerical and evaluation libraries. It does not activate inference.
The C1–C4 examples need no images, database, network or GPU. They exit
unsuccessfully on a failed check, including under Python optimization.

Read the [face-compute/1 specification](src/gpu_accelerated_face_detection/face-compute-1.md)
for typed calls, fixture profiles, limitations and third-party notice locations.
To read the copy installed beside the typed modules, use

```python
from importlib.resources import files

print(files("gpu_accelerated_face_detection").joinpath("face-compute-1.md").read_text(encoding="utf-8"))
```

Licensed under [AGPL-3.0-only](LICENSE).
