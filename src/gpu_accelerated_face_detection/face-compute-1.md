# face-compute/1

## Local Python interface

```python
from gpu_accelerated_face_detection import analysis, gallery, open_gallery_reference, open_session

session: analysis.Session = open_session()
description: analysis.Description = session.describe()
```

Use the keyword-only records in `gpu_accelerated_face_detection.analysis`
and `gpu_accelerated_face_detection.gallery`. Their inline annotations and
`py.typed` ship with this specification. Calls are serial and synchronous.
Keep buffers, mappings and bindings stable until return. Drop the session
to release its configuration. Each call supplies its own data.

On success, cancellation or failure the session releases its references
to borrowed inputs. When consuming a callback failure it detaches the
current synchronous call from the exception, preserving earlier traceback
history. Callbacks see the same active exception as a direct Python call.
Callers own references kept by their readers, callbacks and tasks, including
caller frames that Python links through a stored exception's `__context__`.

| Method | Request | Complete result | Failure |
| --- | --- | --- | --- |
| `describe` | none | `analysis.Description` | |
| `analyze` | `analysis.AnalyzeRequest` | `analysis.Analysis` | `analysis.AnalysisFailure` |
| `reembed` | `analysis.ReembedRequest` | `analysis.Reembedding` | `analysis.AnalysisFailure` |
| `rank` | `gallery.RankRequest` | `gallery.Ranking` | `gallery.RankFailure` |
| `propose` | `gallery.ProposeRequest` | `gallery.Proposal` | `gallery.ProposeFailure` |

Before dispatch, compare the pinned artifact and expected `contract`,
`operations`, `profile`, `providers`, `detector`, `preprocessing`, `reference`,
`weights` (asset name and SHA-256), `spaces` and `policy` with discovery.
Disable the affected operation on mismatch. Here `open_session()` has
no configured profile, weights, providers or active operations. The
`providers` tuple describes the session's active execution providers.
It is neither a list of installed libraries nor proof of device placement.

Use nonblank opaque strings for IDs. Send no paths, names, credentials,
source hashes, catalogue handles or provider receipts. Each operation echoes
`token`, `profile`, `operation` and either `photo` or `revision` for valid
bindings. Check these against the current request and scoped snapshot.
Only `ok` carries a complete result. Failures carry a bounded `reason` and
one of `invalid-input`, `cancelled`, `unavailable`, `resource-limit` or
`failed`. Pixel failures also identify the `stage`. Retain the last good
state on failure, stale results or invalid evidence.

## Pixel records

Supply positive `width` and `height` and upright contiguous sRGB RGB8
`rgb` as bytes or a flat C-contiguous unsigned-byte memoryview of length
`3 * width * height`. A successful empty `observations` mapping means no
faces. Each unique local key identifies one observation with finite
half-open pixel edges (left, top, right, bottom), score, quality tier and
one vector or explicit missing reason per space. Optional landmarks are
image-left eye, image-right eye, nose, image-left and image-right mouth
corners. Each `analysis.Pair(first=..., second=..., kind=...)` joins two
different local keys in one photo. Supply each unordered pair at most once.
The `kind` is `possible-repeat`, `distinct` or `unknown`. Absence means
unknown. Retain hints separately from decisions and remap both endpoints
to verified observation IDs for gallery calls.

For re-embedding, verify the same original. Supply `geometry` keyed by
existing observation ID. Each `analysis.Geometry` carries `detector`,
`preprocessing`, `revision` (the producing profile's `reference.geometry`),
`width`, `height`, `box` and `landmarks` (five points or `None`).
Request a single compatible space ID in the tuple `spaces`.
Join `vectors` and `missing` by observation ID and space. Incompatible
geometry requires fresh analysis.

## CPU gallery

Call `open_gallery_reference(profile=..., spaces=..., policy=...)` with
an immutable tuple of `analysis.Space` and an `analysis.Policy`. Optional
`block_size` defaults to 256 and `cancelled` may be a zero-argument
boolean probe. Invalid configuration raises `ValueError`. The provider
is `cpu-float64`. Each space binds a unique ID and positive dimension.
Encode finite unit vectors as little-endian FP32 bytes, four per element.
Absolute decoded L2 norm error may be at most `1e-5`.

Use `analysis.Space(id=..., dimension=..., layout="fp32-le")` and
`analysis.Policy(id=..., weights=..., thresholds=...)`. Both `weights`
and `thresholds` are tuples of unique name/value pairs keyed by space ID
and threshold name respectively. Every ordered policy branch is required,
including zero-weight branches.
Use nonnegative finite weights summing to one. The reference computes
`math.sumprod` on decoded values and `math.fsum` on weighted dots without
renormalization. No calibration or device parity tolerance is implied.

Both gallery requests bind an immutable scoped `revision`, policy ID,
`rows` keyed by observation ID, remapped pairs and `Constraints`.
Each row contains photo ID, tier, space-keyed vectors and optional reliable
burst ID. Supply tuples of `gallery.ObservationPair(first=..., second=...)`
for `links` and `separations`. Endpoint order is immaterial. Supply tuples of
`gallery.PersonConstraint(observation=..., person=...)` for `memberships`
and `rejections`. Observation IDs and canonical person IDs may have the
same spelling. Links and memberships compose transitively. Separations
and rejections constrain the resulting components. Pair hints confer no
owner authority. Rank and propose return `invalid-input` with reason
`contradictory-constraints` for conflicting decisions or `invalid-gallery`
for malformed facts, including positional tuples and duplicate entries.
Project applicable off-gallery decisions into scope before dispatch.

- Rank a `Query` with observation, photo and vectors. A missing query
  branch is unavailable. Exclude its whole photo and forbidden observations
  before counting incomplete, uncertain or unusable rows as ineligible.
  Score every remaining clear or weak row. Apply optional inclusive
  `cutoff` per face. Order distinct photos by descending best score then
  ascending photo ID, then apply nonnegative `offset` and positive `limit`.
  Hits include all passing matches ordered by descending score then
  observation ID. Check pre-page `coverage` and `ineligible` reasons even
  for empty pages.
- Enable proposals with named thresholds `linkage` and `attachment` in
  [-1, 1], `margin` in [0, 2] and integral `support` of at least two
  independent reliable events. These limits are inclusive. Missing or
  out-of-range proposal settings leave ranking only. Supply `prototypes`
  mapping person IDs to
  clear, complete owner-confirmed examples. Both `incremental` and
  `reconcile` compare against fixed examples. Only reconciliation discovers
  anonymous groups among unmatched clear rows. A tie defers assignment.
  Groups and unassigned IDs partition the rows. Inspect exemplars, scores
  and review reasons. A proposal grants no durable identity or merge.

## Installed examples and limits

Run `python -I -B -m gpu_accelerated_face_detection.examples` offline.

- C1 and C4 use a private synthetic `markers-1` adapter with marker bytes
  `abc`, provider `synthetic`, RGB8 input and policy `dot`. Its fixture hash
  verifies only the marker. It exercises reflected observations and a
  bystander, empty output, failure, duplicate keys and invalid requests.
- C2 uses `single-1` with `test-1` (space x, weight 1) and `dual-1` with
  `weighted` (x and y at 0.75 and 0.25). Both spaces have dimension two.
  Expected decimals use absolute score tolerance `1e-7`. Check B, C, D,
  both exclusions, fusion to 0.7 and missing branches. C4 also exercises
  dimension, NaN and cancellation refusals.
- C3 uses `single-1` with linkage and attachment 0.8, margin 0.05 and
  support 2. Fresh sessions replay hints and corrected constraints in
  memory. The host owns persistent IDs, duplicate imports, disconnected
  sources, stale-result rejection, recovery and package absence (C5).

## Optional CUDA ranking

Use the README's separate Windows x64 CPython 3.15.3 environment. Install
the verified base wheel first, then its adjacent `cuda-win-amd64-cp315.txt`
resource with `uv pip install --offline --no-index --find-links .\wheelhouse
--only-binary :all: --require-hashes -r <lock-path>` in that environment.
Review NVIDIA terms before obtaining CUDA Toolkit 13.2.2, cuDNN 9.28.1.4
and cuSPARSELt 0.8.1.post1. Source torch 2.16.0+cu132 from the PyTorch
cu132 index and the other 24 pinned wheels from PyPI.

Save this as `smoke.py` and run `& $python -I -B .\smoke.py` from the
README's PowerShell session. Use a disposable local process because CUDA
Pathfinder can amend the child's PATH. Preload torch explicitly and keep
IEEE precision throughout. Leave `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE` and
`NVIDIA_TF32_OVERRIDE` unset or zero.

```python
import struct
import torch
from gpu_accelerated_face_detection import analysis, gallery, open_gallery_cuda

torch.backends.cuda.matmul.fp32_precision = "ieee"
session = open_gallery_cuda(
    profile="cuda-trial-1", spaces=(analysis.Space(id="x", dimension=2),),
    policy=analysis.Policy(id="cuda-trial-rank-1", weights=(("x", 1.0),), thresholds=()),
)
info = session.describe()
if info.operations != ("rank",) or info.providers != ("torch-cuda:0-float32", "cpu-float64"):
    raise SystemExit("CUDA ranking unavailable")
v = {"x": struct.pack("<ff", 1, 0)}
result = session.rank(gallery.RankRequest(
    token="t", profile="cuda-trial-1", revision="r", policy="cuda-trial-rank-1", limit=1,
    query=gallery.Query(observation="q", photo="A", vectors=v),
    rows={"b": gallery.GalleryRow(photo="B", tier="clear", vectors=v)},
))
if not isinstance(result, gallery.Ranking) or [(h.photo, h.score) for h in result.hits] != [("B", 1.0)]:
    raise SystemExit("Unexpected ranking")
print("Synthetic CUDA ranking passed")
```

Only `rank` is available after a successful probe. A failed probe leaves
operations empty. Every eligible FP32 branch dot must be finite and within
`2**-20` absolute error of the CPU reference before weighting, including
zero-weight branches. This allows eight FP32 steps at unit magnitude.
Across 93,060 synthetic pairs per seed, maximum absolute errors were
1.51133e-7 for calibration and 1.5584e-7 for validation. A mismatch fails
the call. The hybrid search uses the exact CPU reference for all scores,
cutoffs and ties, with no silent fallback or speed claim.

## Distribution and rights

The lock targets Windows AMD64 CPython with a 3.15.3 floor. The base has
no runtime dependencies. Project terms are AGPL-3.0-only in the wheel's
`.dist-info/licenses/LICENSE`. The separate `reference` extra pins NetworkX
3.7 and NumPy 2.6.0 (see their `.dist-info/licenses/` trees), OpenCV Python
headless 5.1.0.95 (see `cv2/LICENSE.txt` and `cv2/LICENSE-3RD-PARTY.txt`)
and SciPy 1.18.1 (see `.dist-info/LICENSE.txt` and component notices under
`scipy/`). Preserve those distributions' own notices.

There are no trained assets or model digests. The extra supplies no
configured detector or encoder. Keep the optional runtime's third-party
notices with its distributions. Before activation, verify GPU placement
and numerical behavior separately for detection, recognition and exact
search on the target runtime. Model use also requires approved rights
and verified asset digests. The synthetic checks establish no recognition
accuracy, production thresholds or host integration.
