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
passes. By default no additional models are loaded and `validation` is empty.

`FrameReview.observations` keeps every original row, including its vectors
and missing evidence. Use `visible` for the suggested display. Each hidden
key in `suppressed` maps directly to its visible representative. Look up
the original passes in `sources`.

All boxes except validation rejections participate, including rows from the same pass.
In descending detector score order, each unclaimed row takes only
unclaimed boxes overlapping it by **more than 60% of the smaller area** by default
in upright frame coordinates. At exactly the cutoff, neither row can claim
the other directly, but a third leader can claim both. There is no
extra crop or landmark check during suppression. A claimed neighbour cannot extend the group.

This can hide distinct people with overlapping boxes. Pass `overlap_percent=70`
to `inspect_frame` for the previous cutoff. Only the integers `60` and `70`
are accepted. Check `result.overlap_percent` for the active cutoff.

After membership is fixed, the highest-scoring original with a vector
represents the group. If none has a vector, the leader remains visible.
Both choices break ties by larger numeric row index. The reason
`greedy-overlap-over-60-percent-of-smaller-box` (or
`greedy-overlap-over-70-percent-of-smaller-box` at 70%) refers to the leader.
Two members may overlap each other less than they overlap that leader.

Use `revised = result.keep_separate("0", "2")` with two distinct original
keys from this frame to reveal their entire shared group. Other groups
and earlier separations stay unchanged. Keep using the returned view.
These suggestions never
change session results or stored identities. Cancellation and errors
raise without a partial result.

### Optional face presence check

For a local CPU trial with separately authorized checkpoint bytes, use

```python
models = review.ValidationModels(mesh=mesh_bytes, blaze=blaze_bytes)
frame = review.inspect_frame(reference, width, height, pixels, validation=models)
```

The two required buffers must match the [MediaPipe v0.10.21 pins](https://github.com/google-ai-edge/mediapipe/blob/v0.10.21/third_party/external_files.bzl#L312-L344)
for `face_landmark.tflite` and `face_detection_short_range.tflite` respectively.
For additional checks on small regions and possible ears, also pass
`full_range=full_range_bytes` to `ValidationModels` with the separately authorized
[face_detection_full_range.tflite](https://github.com/google-ai-edge/mediapipe/blob/v0.10.21/third_party/external_files.bzl#L307-L309).
The helper checks all supplied lengths and SHA-256 digests before loading any network
into OpenCV DNN once per call, even when no faces are found. It accepts no paths,
downloads nothing and leaves session capabilities unchanged. A bad asset or
malformed network output aborts the call.

After association and before SFace, each upright box gets a `frame.validation`
entry. A mesh presence logit of at least −2 on a 1.5× square crop gives
`retained`. Otherwise BlazeFace checks 1.5× and then 2× crops. A score of
at least 0.6 with centre offset at most 35% on each axis and both dimensions
between 35% and 165% of the original longer side also gives `retained`.
Unsupported boxes with a short side below 256 pixels are `inconclusive` to
reduce missed small faces. Larger unsupported boxes are `rejected`.

The optional third model can change either `retained` or `inconclusive` to
`rejected` under two rules. It uses the same centre and size limits and the
highest scoring qualifying anchor in each 192×192 crop. A missing qualifying
anchor gives no support. The scores below are sigmoid transforms of raw logits,
without probability calibration.

- **Small regions.** For short sides from 32 up to but excluding 256 pixels,
  require a mesh logit below zero and short-range scores below 2/3 on both
  crops. Reject only if all four full-range scores are below 0.05 on 2× and
  3× crops in original and horizontally mirrored orientations.
- **Possible ears.** For short sides of at least 32 pixels and mesh scores
  below 0.9, look for another box with a mesh score of at least 0.9, at least
  twice the short side and overlap at most 25% of the smaller area. On both
  2.5× and 3× unmirrored crops of that same larger box, require full-range
  scores of at least 0.6 and the same ear landmark inside the target box.
  Reject only if all four of the target's own full-range scores are below 0.5.

All remaining boxes proceed to ordinary SFace processing. Nearby real faces
can be rejected, particularly when small or partly hidden.
Rejected boxes keep their original keys, geometry,
scores and sources with unavailable embeddings and no quality cues. They never
enter recognition or duplicate suppression, and `keep_separate` cannot reveal
them. Inspect `observations` to audit possible misses. These thresholds are
experimental choices with no general accuracy guarantee.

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
