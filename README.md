# GPU-accelerated face detection and identity grouping

This development build provides a local CPU reference for ranking supplied
face vectors and proposing groups. An optional CUDA provider checks ranking
products against the CPU reference. Detection and recognition remain
disabled. The wheel includes no trained weights or calibrated matching policy.

## Inspect possible duplicates locally

With the reference extra and a trusted, already prepared private `Reference`,
call `review.inspect_frame(reference, width, height, pixels, small_edge=640)`
from `gpu_accelerated_face_detection.review`. Keep the flat upright RGB8
memoryview stable until return. Omit `small_edge` to use only the configured
passes. No model is located or activated by this helper.

`FrameReview.observations` keeps every original row, including its vectors
and missing evidence. Use `visible` for the suggested display. Each hidden
key in `suppressed` maps directly to its visible representative. Look up
the original passes in `sources`.

All published boxes participate, including rows from the same pass.
In descending detector score order, each unclaimed row takes only
unclaimed boxes overlapping it by **more than 70% of the smaller area**
in upright frame coordinates. Exactly 70% stays separate. There is no
extra crop or landmark check. A claimed neighbour cannot extend the group.

After membership is fixed, the highest-scoring original with a vector
represents the group. If none has a vector, the leader remains visible.
Both choices break ties by larger numeric row index. The reason
`greedy-overlap-over-70-percent-of-smaller-box` refers to the leader.
Two members may overlap each other less than they overlap that leader.

Use `revised = result.keep_separate("0", "2")` with two distinct original
keys from this frame to reveal their entire shared group. Other groups
and earlier separations stay unchanged. Keep using the returned view.
These experimental suggestions can hide distinct faces. They never
change session results or stored identities. Cancellation and errors
raise without a partial result.

### Quality cautions

For a `FrameReview` named `frame`, inspect every detection, including hidden ones.

```python
from gpu_accelerated_face_detection.review import assess_quality

quality = {key: assess_quality(face) for key, face in frame.observations.items()}
```

Each summary keeps the box short side, detector score and original measurements.
Missing measurements give `cues=None` and `missing-cues`. An empty `flags` tuple
means no measured caution. Exploratory flags cover a short side below 64 px,
eye separation below 32 px, absolute eye-line roll above 15°, mean luma outside
50–210 and Laplacian variance below 80. The last two assume the unchanged
112×112 SFace reference crop. A score below 0.80 separately flags weak detection.
Roll is only a proxy. Other pose and occlusion remain unknown. These flags
never exclude detections, change tiers, rank matches or establish identity.

## Review ranked photos

For SFace reference scores, use a session policy without a `cutoff` to keep
lower scores available. With a matching request, inspect one page at a time.

```python
from gpu_accelerated_face_detection import review

page = review.present_ranking(session.rank(request))
if isinstance(page, review.RankingReview):
    start_here = page.first
    more = page.possible
    show_all_remaining = page.expanded
```

`review.band_for_score` uses each photo's best remaining unrounded dot product.
First starts at 0.50, possible runs from 0.40 up to 0.50 exclusive, and expanded
includes everything lower. These exploratory sections give no probability
or automatic identity assignment. [Quality cautions](#quality-cautions) are
independent of these sections and eligibility tiers.

Each section keeps page order and all supporting faces. The original
`page.ranking` retains coverage and revision. No section fills from another
page or restores filtered hits. A `RankFailure` passes through unchanged.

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

## Optional CUDA ranking trial

Before acquisition, review the NVIDIA terms for CUDA Toolkit 13.2.2,
cuDNN 9.28.1.4 and cuSPARSELt 0.8.1.post1, and retain all dependency
notices. Stage the 25 matching wheels in `.\wheelhouse` separately. Use the
[PyTorch cu132 index](https://download.pytorch.org/whl/cu132/torch/) for
`torch==2.16.0+cu132` and PyPI for the other 24. The exact versions and
SHA-256 hashes ship in `cuda-win-amd64-cp315.txt` inside the package.

Outside the checkout, use an installed Windows x64 CPython 3.15.3 and a
new, separate environment. Stop on any failed command. No activation or
persistent environment changes are needed.

```powershell
uv venv --offline --no-python-downloads --python 3.15.3 .cuda-trial
$python = '.\.cuda-trial\Scripts\python.exe'
uv pip install --offline --python $python --no-deps .\gpu_accelerated_face_detection-0.1.0.dev0-py3-none-any.whl
$lock = & $python -I -B -c "from importlib.resources import files; print(files('gpu_accelerated_face_detection').joinpath('cuda-win-amd64-cp315.txt'))"
uv pip install --offline --python $python --no-index --find-links .\wheelhouse --only-binary :all: --require-hashes -r $lock
uv pip check --offline --python $python
```

Run the [synthetic ranking smoke check](src/gpu_accelerated_face_detection/face-compute-1.md#optional-cuda-ranking)
in a disposable worker. This trial leaves the default session inactive.

Licensed under [AGPL-3.0-only](LICENSE).
