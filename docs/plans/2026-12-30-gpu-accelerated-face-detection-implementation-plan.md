# GPU-accelerated face detection and identity grouping

**Implementation plan · 30 December 2026 · Proposed baseline · Personal use only**

**Current decision.**
Build a reusable local Python compute package.
Image Describer owns the single SQLite catalogue, original files, durable identities, review, user-facing commands and metadata export.
This supersedes the earlier second-store and standalone photo-manager design.
There is no independent face database to provision or synchronize.
The package can run its entire numerical test suite with an in-memory caller.

The companion host plan is `image-describer/docs/plans/2026-12-30-face-catalogue-implementation-plan.md`.
This document controls GPU behavior.
The companion controls persistence, schema changes, installation into the host and release to the archive.
The shared contract and order below let either implementer begin without the other checkout.

[Sequence](#cross-repository-sequence) · [Compute boundary](#shared-compute-contract) · [Everyday use](#everyday-use) · [Acceptance](#requirements-and-acceptance) · [Algorithms](#architecture-and-ownership) · [Accuracy tests](#accuracy-tests) · [Slices](#delivery-sequence) · [Software selection](#software-selection-and-unresolved-fit)

## Cross-repository sequence

Use `G` for `gpu-accelerated-face-detection` and `H` for `image-describer`.
G1 means GPU SLICE-001.
H1 means Image Describer SLICE-401.
**H owns final integration.**
The repositories can start together.
No branch, live upgrade, model download or private evaluation follows from accepting this design alone.

| Order        | GPU package                                                                  | Image Describer                                                                                      | Evidence that unlocks the next step                                                                                                              |
| ------------ | ---------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| 0            | Agree on the compute contract and its examples.                              | Agree on the same examples and host ownership.                                                       | Record the accepted plan revisions and `face-compute/1` semantics together. Freeze the fixture expectations before implementing either adapter.  |
| 1 · parallel | G1 proves runtime fit and the in-memory call boundary.                       | H1 establishes durable photo identity on disposable catalogues.                                      | Each proceeds independently. H1 needs neither a GPU nor an installed package.                                                                    |
| 2 · parallel | G2 analyzes pixels. G3 ranks results. G4 proposes groups.                    | H2 imports synthetic responses. H3 adds review and combined search. H4 proves backup and recovery.   | Within each column follow the local prerequisites. Neither column waits for the other. The test double is never a runtime fallback.              |
| 3 · parallel | G5 measures candidates. G6 produces a pinned, independently tested artifact. | H5 qualifies host packaging, optional-provider absence and existing workflows without that artifact. | H5 and G6 can finish in either order. The first joint exercise requires both reports and the exact G6 build.                                     |
| 4 · converge | Supply the unchanged G6 artifact, profile and compatibility evidence.        | H6 runs the installed integration on a disposable copy.                                              | A real caller must reproduce the shared cases, offline behavior and GPU placement. Resolve failures in the owning repository.                    |
| 5 · optional | G7 supplies additional evidence for unattended placement.                    | H7 adds metadata export after H3 and H4, independently of G6.                                        | Neither option blocks the review-only release. Automatic placement requires G7, a repeat of H6 for the exact profile and the owner's decision.   |
| 6 · activate | No database deployment.                                                      | H8 rehearses the upgrade and owns any authorized live cutover.                                       | Require H6 for the chosen build and include H7 checks only when shipping the writer. Deployment and archive processing need their own authority. |

H7 can run alongside step 3.
G7 can run after G6 without waiting for H8.
The numbers distinguish responsibilities, not a requirement to execute optional work.
A standalone catalogue feature can be tested through H5 while GPU eligibility is unresolved.
Leave inference unavailable until H6 passes.
If an artifact, interpretation or fixture changes, compare it with the agreed version and rerun affected checks.
Do not silently change the other project.

## Shared compute contract

**Proposed `face-compute/1`.**
G owns the numerical interface and ships its specification and conformance examples with the package.
H owns admission, persistent state and the public `faces/1` result views.
These plans intentionally carry the same initial contract and sequence for independent implementation.
After acceptance, compare both copies with the pinned producer contract at handoff.
A change to a required field, unit or meaning needs a coordinated version change.
Until there is a released producer, the shared blocks in these two plans are the proposed specification.
The host can begin the photo registry and tests without waiting for a package release.
No runtime dependency on the sibling checkout, shared database library or third repository.

### Call semantics

Use typed local calls with contiguous binary buffers by default.
These are conceptual operations, not published Python symbols.
The proposed session has a no-argument `describe()` and one typed request per `analyze`, `reembed`, `rank` and `propose` call, each returning one typed outcome.
Use the following field names for the v1 fixtures.
Freeze them against both callers at step 0.
Keep native buffers out of JSON.
H can define a local test implementation of this narrow interface without importing G. No external service, file paths, SQL handles, provider receipts, personal names, source digests or catalogue credentials cross the compute boundary.

- **Describe.**
  Return contract version, supported operations, immutable profile ID and weight digests, preprocessing and detector revisions, embedding space IDs, dimensions, numeric format, scoring policy ID and actual execution providers.
  H checks the configured package and manifest before submitting pixels.
  A missing, unsupported or mismatched installation disables only the affected capability.
- **Analyze.**
  H supplies a request token, opaque photo reference, profile ID, width, height and upright contiguous sRGB RGB8 bytes of length `3 × width × height`.
  G returns the token, reference and profile, plus either a completed list or an explicit failure.
  Each observation has a unique result-local key, finite box `[left, top, right, bottom]` in upright half-open pixel edges, detection score, landmark set when available, quality tier and a vector or reason for each requested space.
  Five-point order is image-left eye, image-right eye, nose, image-left mouth corner, image-right mouth corner.
  Use normalized FP32 vectors, little-endian on serialization, exactly `4 × dimension` bytes per space.
  A face without a usable vector remains a detection.
  A completed empty list means no face.
  Failure or cancellation never means an empty success.
- **Re-embed.**
  Given the same verified pixels and compatible stored geometry keyed by opaque observation IDs, return vectors or explicit failures for the requested new space.
  If the geometry cannot satisfy the new alignment contract, require new analysis.
  Never attach a vector by row order alone.
- **Rank.**
  H supplies an immutable, scoped gallery revision, query, space and policy, eligible face IDs with photo references and vectors, and applicable exclusions.
  G scores the entire eligible gallery, excludes the query photo, applies face-level exclusions before reduction and orders distinct photos by descending best eligible score then stable opaque photo ID.
  Return matching face references and scores for each photo, with the input revision.
  Apply paging after reduction.
  H resolves locations and display names.
  An empty successful search is distinct from an unusable query.
- **Propose.**
  H supplies the scoped revision, policy, opaque IDs, compatible vectors, quality tiers, reliable burst evidence when available, existing examples and active positive and negative constraints.
  G returns candidate members, exemplar references, supporting scores, ambiguity reasons and unassigned observations.
  The same operation supports incremental matching or explicit reconciliation.
  G never issues a durable person ID, commits a merge or treats a previous guess as confirmed evidence.

H binds every token to the private catalogue, current generation, selection, original, effective profile and applicable revision before dispatch.
G echoes the token and operation identity.
G validates numerical inputs.
H validates returned bindings, cardinality, geometry, finite scores, dimensions, vector norms under the frozen tolerance, known IDs and active constraints.
Reject unknown versions, duplicate keys, partial success masquerading as complete or stale results without changing the last good state.
Recheck only relevant dependencies.
An unrelated caption edit need not discard good inference.
A correction invalidates a stale grouping proposal, not a vector for unchanged verified pixels.

Cancellation, invalid input, unavailable model, insufficient resources and internal failure are separate outcomes with bounded diagnostics.
H may retry the same unfinished work after the cause clears.
No write transaction spans decoding, model loading, GPU work or a user prompt.
A restart loses only computation that H had not committed.
Runtime caches are disposable and must be invalidated when the bound inputs change.

### Minimum fixture records

Use named fields rather than positional tuples except for pixel geometry and vectors.
The following record shapes are the proposed minimum for independently constructed test doubles.
The session factory and transport are private to the adapter.
Both sides can implement the semantics before package installation.

- `describe()` returns `contract`, `operations`, `profile`, `detector`, `preprocessing`, `weights`, `spaces`, `policy` and `providers`.
  A space binds its ID, dimension and vector layout.
  A policy binds thresholds and ordered `(space, weight)` entries.
  A single space has weight one.
  A weighted combination is a scoring policy, never a new stored copy of both vectors.
- Each call carries `token` and `profile`.
  The response echoes both, plus `status` and either its complete operation result or `reason`.
  Use `ok`, `cancelled`, `invalid-input`, `unavailable`, `resource-limit` or `failed`.
  An analyze request adds `photo`, `width`, `height` and `rgb`.
  Its result has `photo`, `observations` keyed by local IDs, and `pairs`.
  An observation contains `box`, `score`, `tier`, optional `landmarks` and space-keyed `vectors` or `missing` reasons.
  One outcome per requested observation and space.
  Re-embedding adds `geometry` keyed by existing observation IDs and `spaces`, returning `vectors` or `missing` keyed by observation then space.
- Each pair references two local keys in the same photo with `kind` equal to `distinct`, `possible-repeat` or `unknown`.
  Missing evidence means unknown.
  A possible repeat includes mirrors and screens.
  H maps both endpoints to durable IDs and retains these revisable hints separately from owner constraints.
  Remap only verified correspondences on redetection.
  A new session receives the same hints.
  No hint overrides an owner decision.
- Gallery calls add `revision`, `policy`, `rows` keyed by observation ID, `pairs` and `constraints`.
  Each row supplies `photo`, `tier`, `vectors` and optional `burst`.
  Constraints express confirmed links, separations and person-level rejections with opaque IDs.
  Rank adds `query` and `limit` and returns ordered `hits` with photo and matching observation scores.
  Propose adds `mode` and `prototypes` and returns `groups`, `unassigned` and `review`.
  Both echo `revision`.
  Revisions identify immutable scoped snapshots.
  A large gallery may be served in blocks under that same binding.
- For each requested branch the query and eligible gallery rows supply the corresponding unit vector.
  Validate compatible dimensions per branch, nonnegative weights summing to one and finite results.
  Missing query branch means unavailable.
  Mark incomplete gallery rows ineligible with explicit reasons and count them in coverage.
  Never silently renormalize weights.
  Only a separately selected and calibrated policy may rank using fewer branches.

### Shared examples to freeze

Use test-only fixtures with no private images or trained weights.
H supplies a deterministic test provider on its side of the interface.
G uses an in-memory caller.
Write the expected answers independently of either implementation.

| Case            | Input                                                                                                                                                                                                                   | Required outcome                                                                                                                                                                                                                                                                                                                                        |
| --------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| C1 · identity   | Two locations share original B. Upright B contains reflected faces b1 and b2 and bystander b3.                                                                                                                          | H requests one analysis and assigns three stable observation IDs. A second unchanged import submits nothing. A completed empty result for another photo is recorded distinctly from a failure.                                                                                                                                                          |
| C2 · ranking    | Query q on A. In a test-only scoring fixture b1 and b2 score 0.94 and 0.93, c1 on C scores 0.92 and d1 on D scores 0.91.                                                                                                | First three results are B, C, D. Excluding b1 leaves B at 0.93. Excluding both removes B. For a second case, fuse scores 0.8 and 0.4 at weights 0.75 and 0.25. Expect 0.7. Remove one vector and expect ineligibility. Verify using unit vectors `[s, sqrt(1 − s²)]` against `[1, 0]` within FP32 tolerance, independently of any production dimension. |
| C3 · correction | First submit a possible repeat b1–b2 and a distinct b3 in B. Restart the session. Then confirm b1 and b2 together and separate b3. A weak candidate could bridge the two people. A late result predates the correction. | Before confirmation neither force sameness nor make the repeat a permanent separation. No direct or transitive forbidden union. H discards the stale proposal. Reconciliation and restart preserve the correction.                                                                                                                                      |
| C4 · refusal    | Invalid RGB length, wrong profile, wrong vector dimension, NaN, duplicate result key, cancellation or disconnected source.                                                                                              | Refuse at the owning boundary. No fabricated zero-face record, partial assignment, provider request or loss of earlier work.                                                                                                                                                                                                                            |
| C5 · delivery   | Remove the optional package, then present an incompatible build.                                                                                                                                                        | H5 owns this absence test. H still opens descriptions, saved groups and backup. Analysis explains its unavailability. No silent CPU substitution or provider call.                                                                                                                                                                                      |

C1–C5 prove the boundary.
They cannot establish recognition accuracy or actual accelerator placement.
Use separate labelled, authorized evidence for those claims.

## Everyday use

**Start with a folder and one question.**
Pick a face in a photograph and find the other photos of that person.
Show the best matches immediately after indexing.
Let the owner open an original, dismiss a mistake and carry on browsing.
The next import should reuse that work without asking the owner to operate a machine learning pipeline.

Accuracy comes first.
Recover small and difficult faces from the original pixels.
Be generous about what can appear as a search suggestion and conservative about what becomes persistent identity evidence.
A missed suggestion costs another search.
A wrong automatic match can spread through an album and make future results worse.

| Moment            | What the owner does                                   | What Image Describer shows or does                                                                                                                                                |
| ----------------- | ----------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| First import      | Choose a folder of originals and start.               | Check the installed profile once, scan supported still images, show progress and open the results. Keep exceptions in one summary.                                                |
| Find someone      | Choose a photo and select one of its numbered faces.  | Show distinct matching photos with the relevant face marked. Keep the query visible. Offer the next page, a different example and access to the original.                         |
| Fix a result      | Reject a particular match or confirm another example. | Update the current results, preserve the scroll position and remember the decision. Never require the rest of the review queue to be processed.                                   |
| Add more photos   | Run the same import again.                            | Reuse the saved folder and qualified profile. Resume incomplete work, process additions and show what changed. With no changes, finish without model runs, regrouping or prompts. |
| Return later      | Reopen the local library.                             | Show the last completed results and optional pending review. Browsing existing groups and corrections works without loading a model.                                              |
| Save face regions | Select the desired location and preview its metadata. | Show which confirmed faces would be included. Write a sidecar or a new JPEG only on request.                                                                                      |

**Worked example.**
A portrait is the query.
A second original shows the same person twice in a mirror and a bystander.
Another folder contains a byte-identical copy of that second original.
A third photo contains a similar-looking stranger.

The mirror photo occupies one result position.
It can show two matching boxes and two file locations.
The bystander remains independent.
Rejecting the stranger removes that match for the selected person.
It leaves the stranger searchable in their own right.
On the next import, a new shot of the same person can appear without the rejected match returning.
This is the first acceptance story to run through the installed reader.

### What changes from the first proposal

At `61ffdfc6ad70ffe92cac7698312aeacb88fb15b1` the repository contained only the previous plan and licence.
This revision supersedes its delivery order and proposed operations.
No code, tests, deployed schema or accepted implementation checkpoint depends on the earlier slice numbering.

- **Prove retrieval first.**
  A useful private search needs neither a named identity nor a fully labelled archive.
  Require a small independent fixture in the first slice.
  Expand the benchmark when choosing a better model or enabling automation.
- **Keep repeat use cheap.**
  One local library, one chosen profile and one writer cover the ordinary case.
  Avoid rebuilding the entire graph, re-running detection or asking for review after every small import.
- **Evaluate what the owner sees.**
  Use one false-positive budget throughout detector comparison.
  Rank search by distinct correct photos near the top.
  Test automatic identity errors separately, including wrong attachments that never merge two existing groups.
- **Recover in proportion to the change.**
  Retry a failed photo, undo a correction and back up before incompatible changes.
  Defer a separate deletion journal, managed export tracking, background service and multiple live generations.
  Each adds another way routine use can fail.

### Scope and evidence

This project supplies the model profiles, detection, alignment, embedding, exact scoring and constrained grouping algorithms for personal still photos on Windows with an RTX 4090.
Image Describer calls those algorithms after it verifies and decodes each selected original.
The shared catalogue proposal builds on the uncommitted happy-path and normalized-output draft in this checkout and the host inspected at `ee75a7f98e02a917ad662ee0e136c3a9b2dfc44e`.
No model or package existed in this repository at inspection.

Evaluate the accuracy-first recommendations in *GPU Face Detection and Clustering*.
No public identification, live video, training, cloud inference, commercial profile, automatic naming or change to AI Processor is included.
This package never opens the host database, reopens a source path, launches a provider, saves named people or modifies a photograph.

**Publication boundary.**
This project is licensed under the [GNU Affero General Public License](../../LICENSE), version 3 only (`AGPL-3.0-only`).
Personal use describes the deployment target.
It adds no restriction to that licence.
Third-party components retain their own terms.
This public plan contains no archive samples, private document links, identity labels, weights or private evaluation results.

The previous read-only Image Describer analysis counted one latest description per original.
Frequent mirror selfies, close portraits, phones, glasses, profiles, concerts and small background subjects motivate the test cases.
The original and caption renditions often differ substantially in resolution.
Captions help choose samples.
They cannot establish who appears, whether two people match or how many faces were missed.
Keep private counts, filenames, labels and source links out of Git.

| Evidence and uncertainty                                                                    | Intended outcome                                                | Measure at a candidate change                                                                 |
| ------------------------------------------------------------------------------------------- | --------------------------------------------------------------- | --------------------------------------------------------------------------------------------- |
| MOT-001. Smaller copies lose detail. The recoverable face count is unknown.                 | OUT-001. Find real faces in close-ups and distant groups.       | Recall at a fixed false-positive budget per original, including misses by size.               |
| MOT-002. People recur across events and reflections. No identity benchmark exists yet.      | OUT-002. Find the right photos and keep different people apart. | Distinct correct results on the first page, wrong assignments, lost coverage and corrections. |
| MOT-003. The owner returns to the same growing archive. A rebuild could lose previous work. | OUT-003. Preserve private decisions and minimize repeated work. | Inference calls on repeat import, manual interruptions and correction survival after restart. |

Keeping only caption search avoids any new processing but leaves the cross-photo question unanswered.
The owner benefits from retrieval.
Everyone pictured bears the cost of a false association or disclosure.

**HISEW route.**
Apply the planning, risk, reuse and verification guidance from `software-engineering-workflow` at `2970145d84b757a07206d6b9802eefde093fbefc` directly, without the engine.
R2 reflects persistent biometric data, private associations and the cost of losing corrections.
The owner accepts the exact requirements and any changed exposure or accuracy trade-off.
The GPU maintainer owns the artifact and numerical evidence.
Image Describer owns installed integration and recovery.
Independent verification applies to the actual change before release.
It adds no steps to an ordinary import.

This revision authorizes no implementation, acquisition, private evaluation or deployment.
Examples in both plans are design fixtures.
G1 is ready for an authorized trial after baseline acceptance and the applicable artifact checks.
There are no measured model results or established runtime targets yet.

## Requirements and acceptance

Each row pairs a requirement with its observable quality scenario.
Package checks and the corresponding host cases cover these IDs.
Correctness and privacy are hard conditions.
Accuracy comparisons use the [selection rules](#accuracy-tests).

The criteria describe the combined outcome.
G checks the numerical portion using opaque references and synthetic examples.
H owns the source, persistence and user-level checks.
H-only obligations do not require a second implementation here.

| Requirement and outcome                                                    | Scenario and acceptance criterion                                                                                                                                                                                | Decision                      |
| -------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------- |
| REQ-001 · OUT-001. Read verified originals.                                | QA-001 / AC-001. Rotated or mirrored files display correct corners and face boxes. A second path reuses verified bytes. A changed file never inherits the old identities.                                        | DEC-001                       |
| REQ-002 · OUT-001. Recover real faces.                                     | QA-002 / AC-002. Count a face at a tile seam once and preserve two distinct adjacent faces. Adopt an extra pass only if it improves recall within the same false-positive budget per photo.                      | DEC-002                       |
| REQ-003 · OUT-002. Compare compatible faces.                               | QA-003 / AC-003. Independently prepared crops and embeddings agree under frozen tolerances. Reject missing required landmarks, invalid vectors and mixed spaces.                                                 | DEC-003                       |
| REQ-004 · OUT-002. Find the right photographs.                             | QA-004 / AC-004. The worked example and ties across batches produce the same ordered distinct photos as exhaustive reference scoring. Every result opens the intended verified source or explains why it cannot. | DEC-004                       |
| REQ-005 · OUT-002. Prevent identity contamination.                         | QA-005 / AC-005. A reflection can match the subject. A weak face or repeated burst cannot bridge two people. A confirmed separation survives every import order and rebuild.                                     | DEC-005                       |
| REQ-006 · OUT-002 and OUT-003. Make corrections stick.                     | QA-006 / AC-006. Correct one suggestion, quit mid-review and reopen. Keep the decision, remaining work and ability to undo. Defer without recurring prompts.                                                     | DEC-006                       |
| REQ-007 · OUT-003. Resume ordinary work.                                   | QA-007 / AC-007. Interrupt a folder import, add a file and rerun. Match a clean import after reconciliation without repeating completed inference. Preserve decisions on restore.                                | DEC-007                       |
| REQ-008 · OUT-003. Stay private and local.                                 | QA-008 / AC-008. Work offline. Changed or unapproved assets cannot run. A refused input cannot escape through diagnostics, artifacts or a fallback.                                                              | DEC-008                       |
| REQ-009 · OUT-001 and OUT-002. Measure the actual improvement.             | QA-009 / AC-009. Count misses and abstentions on a fixed set of queries. A higher score obtained by dropping hard cases or counting duplicate photos fails.                                                      | DEC-009                       |
| REQ-010 · OUT-003. Keep a single authoritative representation.             | QA-010 / AC-010. Two paths, two reflections and one person require one photo record, two face observations for that person and one name. Rename once without touching geometry or embeddings.                    | DEC-010                       |
| REQ-011 · OUT-002 and OUT-003. Transfer confirmed face regions on request. | QA-011 / AC-011. Both metadata profiles recover the approved faces on a rotated photo. No source bytes change, no names appear by default and a conflict leaves existing metadata intact.                        | DEC-011                       |
| REQ-012 · OUT-003. Compute independently.                                  | QA-012 / AC-012. The installed package passes its boundary tests without a database, credentials, original paths or Image Describer. A stale response cannot override newer host state.                          | Shared contract, G1–G6 and H6 |

## Architecture and ownership

The GPU package owns only the operation in progress and reusable model resources.
The host owns the photo, its authorized locations, the active observation set, vector rows, profiles selected for use and all human decisions.
Native buffers may be borrowed for a call.
Release references on completion, cancellation or failure.
A retained gallery cache is private to the bound session and invalidated on revision change or close.
Never retain images as a hidden second catalogue.

### DEC-001. Start from the original

H resolves the selected occurrence through `prepared_files.original` and its source checks, then calls the full-resolution display decoder in `renditions.py` and `heif.py`.
It owns EXIF, color conversion, HEIF container transforms, limits and mapping back to stored pixels.
An unsupported HDR image, invalid orientation or replaced source stops there.
A caption rendition is never a substitute.
See H2 for the consumer proof.

G takes only the already upright native-resolution RGB frame.
Check dimensions, exact buffer size and layout.
Never rotate it a second time.
Return floating-point half-open boxes in upright pixel edges.
Invert internal scaling, cropping, padding, tile and flip transforms exactly once.
Reject non-finite, inverted or irrecoverably out-of-bounds geometry.
Test an asymmetric image with independent corner markers through the public package call.
The H6 reader verifies the final overlay.

### DEC-002. Recover faces at different scales

Start with a landmark-producing detector on the full frame.
Compare a 1600-pixel long edge with a smaller global pass for faces filling the frame.
For originals over 1600 pixels, evaluate native 1280 × 1280 tiles at 20% overlap.
Shift the final window to the border.
Deduplicate identical windows and invert scale, padding and reflection for both boxes and landmarks.

Test the reason for tiling directly.
A 100-pixel face on a 4032-pixel edge shrinks to about 35 pixels on a 1408-pixel caption copy.
The native tile keeps all 100.
Check detection and subsequent retrieval, since extra boxes with unusable landmarks may add review work without finding more people.

Compare ordinary suppression with calibrated weighted boxes fusion.
Merge only geometrically compatible observations.
Retain a consistent set of landmarks and restore left/right indices after a flip.
Two passes over a face are one observation.
Two actual reflections remain two observations.
Inspect crowded edges before adding a second detector or mirrored global pass.

### DEC-003. Align consistently and retain usable evidence

Use a single qualified encoder initially.
Add research candidates only when the [eligibility checks](#checkpoint-eligibility) and a measured failure justify them.

Start with five landmarks and a similarity transform to each checkpoint's training template.
Evaluate a dense refiner on landmark drift under tilt and occlusion.
Use it to recover the five points without non-rigidly reshaping the face.
Keep model-specific crop size, RGB/BGR order, range, landmark ordering, normalized keypoint coordinates, interpolation and flip behavior in a tested manifest.
A missing landmark required by KP-RPE is an unavailable result.

Compare CVLface ViT-B KP-RPE WebFace12M alone with AdaFace IR-101 WebFace12M alone and their combination when cleared.
For each encoder evaluate the original and horizontally flipped crop, including transformed landmarks.
Normalize outputs, sum and renormalize.
Retain separate FP32 unit vectors.
Reject zero norm, NaN, infinity and dimension mismatch.
Store pre-normalization magnitude only where the model gives it a defined meaning.

For two 512-dimensional branches compare weighted cosine scores with a 1024-dimensional concatenation scaled by square roots of nonnegative weights summing to one.
Test the endpoints and interior weights on calibration data.
The paper's 55/45 split is a hypothesis.
If a branch is unavailable, refuse that space.
A single encoder has its own calibrated space and thresholds.

Record face size, eye separation, blur, occlusion, exposure, pose and quality independently of detection confidence.
Compare learned quality and pose models with simple measured cues.
Use these signals to route uncertain faces and select useful exemplars.
Screens, prints, posters, artwork and reflections merit context flags.
A photograph of a print can be a valid archive photo.
No liveness score alone can discard it.

Keep low-quality detections inspectable even when a usable vector cannot be produced.

### DEC-004. Rank photos, then explain the matches

**Worked ranking check.**
Suppose a query yields scores of 0.94 and 0.93 for two reflections in photo A, 0.92 for B and 0.91 for C. The first three results must be A, B and C. Taking the top three faces first would hide C. A second path to A must make no difference.
These are illustrative scores, not thresholds.

1. H selects the numbered face in the upright image.
   H may preselect a single usable face.
   For an empty scene or unusable crop, explain the reason and offer another original.
   Never pick a different person silently.
2. Exclude the query original and its copies.
   Apply active rejections to matching observations before ranking.
   Compare against all eligible vectors in the selected space.
   A face outside every group is still eligible.
   Keep unconfirmed suggestions separate from confirmed membership.
3. For each original retain the highest eligible face score.
   Keep additional passing boxes as context.
   Do not boost the score for multiple faces or multiple locations.
   Sort by descending score, then the stable opaque photo ID supplied by H.
   Page only after the per-original reduction.
   Keep paging against the same library revision.
   If it changes, refresh the results and preserve the selected photo when possible.
4. H displays a local contact sheet with numbered results, the query, highlighted evidence and a way to open the full image.
   Distinguish an uncertain suggestion from a confirmed match.
   Never present a raw cosine value as a probability.
   A rejected face can leave another valid depiction in the same photo.

Use FP32 CUDA matrix products over bounded blocks.
Disable reduced precision and verify actual placement.
Compare ranks and boundary decisions with independent CPU float64 dot products of the stored vectors.
Establish a tolerance from measured parity.
Recompute near-cutoff and near-tied scores within that tolerance on the reference path.
Keep boundary ties until deterministic ordering.
Exact vector search cannot guarantee a correct identity.

For N faces of width D, one query takes order ND work.
An FP32 matrix uses 4ND bytes.
A score block of B queries by C candidates needs 4BC bytes plus workspace.
Stream reductions across blocks.
Never allocate an archive-wide square score matrix.
Measure peak host and device memory with the desktop in use.
On memory pressure shrink the batch and retry the same work.
Pause with a resumable reason if one item still cannot run.
Keep precision and gallery coverage fixed.

### DEC-005. Form groups without turning guesses into evidence

**First usable groups.**
Suggest anonymous groups from strong, distinct examples.
Keep a singleton searchable.
Offer other likely members beside the example the owner chose.
A confirmed match adds one specific observation.
It does not confirm the entire proposed group.
Until automatic placement qualifies, proposals stay visibly provisional and cannot teach subsequent imports who a person is.

| Observation                                   | May appear in search         | May establish or expand a group                                                                         |
| --------------------------------------------- | ---------------------------- | ------------------------------------------------------------------------------------------------------- |
| Clear, aligned face with usable evidence      | Yes                          | May seed a proposed group. Use for automatic placement only under a qualified policy.                   |
| Small, blurred, oblique or partly hidden face | Yes, if the vector is usable | Attach only to an established group with sufficient evidence. Never seed, bridge or become a prototype. |
| Uncertain depiction or unusable vector        | Inspect in its original      | Hold for review. A failed embedding cannot participate in similarity scoring.                           |

**Same-photo rule.**
Distinguish repeated detections, repeated depictions and different people.
Deduplicate pass overlap before identity reasoning.
Default to keeping different faces in one scene apart when assigning automatically.
A plausible reflection, screen or collage withholds a hard separation for that pair.
It never proves a match.
If uncertain, preserve both boxes and allow an explicit “same person” decision.
Do not exclude the whole photo or change the bystander's evidence.
A confirmed separation overrides a high model score.

**Adding a photo.**
Compare against a few real examples of each established person.
Begin with the best confirmed example and add distinct poses or dates when they improve retrieval.
Test the paper's 3–12 medoids only if needed.
Take the best compatible exemplar per person and rank the two best distinct people before applying the winner’s threshold.
Include a runner-up just below that threshold when testing the margin.
Calibrate with the actual number of exemplars so a heavily photographed person cannot win by volume alone.
Require calibrated similarity, support and separation from competitors.
An absent runner-up alone proves nothing.
Never join two existing people because of one new match.

**Reconciliation.**
Use the same assignment and exclusion rules for batch imports and individual additions.
For initial discovery or an explicit rebuild, test mutual nearest neighbors and shared-neighbor support to nominate possible groups.
Merge eligible groups by constrained average linkage.
Include all cross-group core pairs in the mean, even pairs absent from the neighbor graph.
Check exclusions across the entire proposed union.
A chain A–B–C cannot defeat an A–C separation.
Attach weak faces last.

Count exact duplicates once.
When reliable burst membership is available, choose one deterministic representative per burst per candidate person for support, neighbor nomination and prototype choice.
Average scores within each pair of bursts before weighting the independent pairs equally in linkage.
Keep all originals searchable.
Treat uncertain burst membership as weak support.
Do not collapse different people in the same event.
Test one burst repeated twenty times against two independent events.
The repetition must not reverse the identity decision.

A full discovery pass can take order N²D work.
Run it for initial discovery, explicit reconciliation or a relevant model or policy change.
A one-photo import searches existing examples and updates affected suggestions.
Flag ambiguous cross-group consequences for review.
An unchanged import schedules no graph work.
Verify the same reconciled partition across shuffled inputs, allowing temporary incremental differences and harmless anonymous ID changes.

### DEC-006. Honor corrections supplied by the host

H presents comparisons, applies confirm, reject, defer, split, merge and undo, resolves personal labels and stores decisions.
G enforces the active positive links, exclusions and support rules for the given revision.
Return ambiguity or contradictory constraints for H to display.
Never infer that a deferred proposal is confirmed.
H3 and C3 test the same chain from opposite sides.
A name change cannot change a numerical result.

### DEC-007. Make completed work reusable without owning the store

H decides whether cached data is current and requests work only for missing or incompatible inputs.
A changed path alone cannot trigger a new vector for identical verified pixels.
G declares its profile dependencies and supports re-embedding without redetection where alignment is compatible.
It returns a complete result for one original or an explicit failure.
H allocates durable IDs, binds result keys, validates the response and commits the accepted records together.
Retry reuses the same logical inputs.
G never advances a host checkpoint.

A correction changes constraints, a score change affects assignment and ranking, an encoder change requires a new space, and an incompatible decoder or detector change invalidates observation correspondence.
Rebuild only affected G state when H requests it.
Simulate an interrupted call followed by a fresh session.
Compare to uninterrupted computation.
H2 and H4 establish durability and recovery.

### DEC-008. Keep setup separate from daily use

Verify a reviewed, pinned profile once at installation or change.
Record model provenance, exact digest, permitted use, preprocessing, output dimensions, runtime and calibrated policy.
Check artifact integrity before model loading.
Reuse loaded models for a run.
Refuse an altered or ineligible asset before execution.
If inference is unavailable, keep existing results readable and say which operation needs repair.

Use only vetted formats and local assets.
Disable automatic downloads, external inference, telemetry and remote code loading.
A diagnostic contains the failing stage, profile reference and bounded reason.
Keep pixels, landmarks, vectors, personal identifiers, paths and source digests out of logs and distribution artifacts.
H owns the private application directory, previews, access, backup and export.

## Accuracy tests

### DEC-009. Choose the most useful eligible model

**Start small.**
Use a private, independently labelled pilot with examples from several events.
Include a large close-up, a group at a tile edge, a reflected subject and bystander, a burst, a similar-looking stranger, glasses, a dim scene, a true negative and an unknown person.
One photo can cover several cases.
The pilot finds obvious failures.
It does not estimate a rare error rate.

**Expand when a decision needs it.**
Keep a representative sample separate from deliberately hard examples.
Label the cases that distinguish the contenders before looking at predictions.
Use pseudonymous identities, face boxes, repeated depictions, event membership, known exclusions and an explicit uncertain category.
A visible but unidentifiable face still counts toward detection.
Leave disputed identities out of identity truth and report their count.
A fixed quota of 1,000–2,000 labels is unnecessary for the first useful search.

**Freeze the comparison.**
Separate calibration from the final test by event and near-duplicate family.
Freeze actual enrollment photos, query faces, gallery membership, query-to-gallery relevance, unknown probes, exclusions and score rules.
Choose thresholds on calibration data only.
Keep the same originals for every contender.
Exclude same-event gallery hits from the cross-event test.
Include known people across different events.
Keep unknown people absent from enrollment.
A missed query, failed enrollment or decode failure counts as lost coverage.
A redesign informed by the final set needs fresh held-out cases.

### Three decisions with different costs

1. **Detection.**
   Match predicted boxes one-to-one with independent labels at intersection over union of 0.50.
   Report sensitivity at 0.75.
   Count extra detections as false positives.
   Fix a false-positives-per-photo budget from the eligible reference on calibration data.
   Freeze the operating point for each candidate.
   On the untouched set report actual false positives per photo and recall, including small faces and large portraits separately.
   A candidate exceeding the budget fails the comparison.
   Extra boxes alone do not justify promotion.
2. **Search and review.**
   Compare the first ten distinct other originals per query, or the available gallery if smaller.
   Apply the same frozen suggestion threshold to known and unknown probes before filling the page.
   Unrestricted browsing is a separate feature and earns no credit.
   For each known query divide relevant suggestions on that page by the smaller of ten and the number of eligible relevant originals.
   Average within person, then across people.
   Report first-correct rank, empty queries, wrong suggestions per page and the fraction of unknown probes receiving a suggested match.
   A known query with no eligible cross-event positive is unscorable and must be identified before testing.
   A failed query or an empty suggested page with a known positive scores zero.
   On unknown probes count a false suggestion only when at least one result passes the frozen suggestion threshold.
   Keep lower-ranked browsing visibly separate.
   Select the higher retrieval score at no worse unknown-person suggestion rate and no loss of coverage.
   Keep the simpler reference on a tie or inconclusive evidence.
3. **Automatic grouping.**
   Use the actual gallery size.
   Measure wrong incremental assignments, weak attachments, graph unions and merges before owner correction.
   Require zero observed automatic placements of distinct people together on the frozen set, zero violated exclusions and useful correct coverage.
   Compare correct coverage on the same eligible faces, including abstentions in the denominator.
   Require no loss against a previously qualified automatic policy.
   If there is none, report the gain over review-only operation and the observed error uncertainty to the owner before first activation.
   A policy that assigns nobody cannot pass.
   Keep uncertain actions as suggestions.

**Sanity check for the scorer.**
For a query with three relevant originals, two correct originals and a duplicate copy yield 2/3.
If another query for the same person has a known positive but the detector misses its face, that query scores zero.
The person's average is 1/3.
If a stranger joins that person's group as a weak attachment, automatic qualification fails even when the explicit merge counter reads zero.

Report raw totals and uncertainty by independent event and person.
Restrict conclusions when support is sparse.
Zero observed mistakes cannot prove a population error rate.
Inspect rare guests, repeated depictions and difficult cases separately.
Use cluster splits, mixed groups, B-cubed scores and reviews per 100 originals to diagnose a surprising result.
Do not select a winner from a single aggregate F1 score.

Keep the strongest eligible single model as the reference.
On calibration data change one factor at a time where possible.
Test a second encoder for verified identity misses, another detector for verified missed faces and a refiner for demonstrated alignment errors.
Compare the combined candidate end to end on untouched data.
Retain the simpler configuration unless the extra work improves the intended outcome.
If precision and coverage conflict, keep the current qualified behavior and report actual examples and trade-offs privately.

## Canonical data and operation results

### DEC-010. Store one fact once and return the smallest useful view

Optimize for **lossless reconstruction of the required facts at the lowest practical cost**.
Changing an encoding cannot increase the information in the observations.
Random IDs, extra decimal digits and high-entropy noise can increase byte counts without improving results.
Measure bytes per original and face, response size for a representative page, inference reuse and read latency together.
Never improve density by dropping uncertain observations or rounding away meaningful geometry.

G owns the computation types in `face-compute/1`.
H owns normalized SQLite relations and all `faces/1` views.
Return one box per observation, each distinct vector once per space and references for subsequent operations.
Do not copy model descriptions, person names or file locations into face results.
The host plan contains the canonical snapshot and the operation examples.
There is no SQL dependency in G.

A 512-component vector occupies 2,048 payload bytes.
Two encoders need 4,096 bytes per face, before indexes.
Persisting a further 1024-component concatenation would double that payload.
Compute weighted scores from the two individual vectors, or build the concatenation transiently.
Keep scores with the request or the particular decision that used them.
Test compression on representative data only if storage matters.
Compression ratio alone cannot establish semantic correctness.

### DEC-011. Preserve metadata geometry for the host

H7 exclusively owns XMP writing and the metadata command, including both MWG and IPTC mappings and independent readback.
G supplies upright geometry only.
For the host's 4000 × 3000 orientation-6 fixture, G sees a 3000 × 4000 RGB image.
Its accepted box `[600,400,1200,1400]` stays in that space.
H converts it to stored edges `[400,1800,1400,2400]` once.
Changing a name or writing a sidecar requires no GPU work.
G can be absent while the host exports confirmed results.

## Delivery sequence

Each GPU slice runs through an in-memory caller without Image Describer, a database or access to the owner's catalogue.
H verifies actual persistence and presentation.
The upstream maintainer can work within `src/gpu_accelerated_face_detection/` and `tests/`.
These are predicted locations.
No runner exists in the starting repository.
Once packaging exists check the proposed `uv run --frozen python -m pytest` invocation and test the installed wheel outside the checkout.

### SLICE-001 · Establish a usable numerical boundary

**G1 after step 0.**
REQ-001, REQ-003, REQ-008, REQ-010 and REQ-012.
DEC-001, DEC-008 and the shared contract.

Exercise the [first runtime trial](#first-runtime-trial) through a minimal caller, one eligible detector and one encoder.
Use synthetic or approved public RGB inputs with known geometry.
Compare a clear face with another example and a genuine negative.
The contract, accepted fixture values and host refusal cases are available to H immediately.
A model download or private album is unnecessary for H.

**CHECK-001.**
Verify configuration discovery, round-trip token identity, malformed buffer refusal, no network attempts and C4.
Distinguish an unsupported runtime from a valid empty result.
Record model-specific device placement and numerical parity.
A CPU reference unblocks comparison only.
If the Windows runtime cannot load, continue fixture and algorithm work but hold G6 GPU claims.
Discard disposable inputs after the trial.

### SLICE-002 · Return usable detections and vectors for one original

**G2 after G1.**
REQ-001 through REQ-003, REQ-007, REQ-008 and REQ-012.
DEC-001 through DEC-003 and DEC-007.

Return upright observations for small groups, close-ups, phone occlusion, a true negative and two reflections.
Start with one global pass and one encoder.
Add the tiled candidate without changing identity semantics.
Support re-embedding supplied compatible geometry.
Mark unusable crops separately while retaining boxes.

**CHECK-002.**
Compare against independent landmarks, known corner markers and labelled boxes.
Use C1, C4 and the same content under two tokens.
Exercise tiles at the edge, a seam, a missing keypoint, wrong channel order, invalid vector norms and cancellation.
Verify output keys bind vectors to the correct box even after reordering.
Withhold a regressing profile and keep the baseline.

### SLICE-003 · Return ranked distinct originals

**G3 after G2.**
REQ-003, REQ-004, REQ-007 and REQ-010.
DEC-003, DEC-004 and DEC-010.

Accept a supplied gallery with no filesystem lookups.
Return useful neighbors for a numbered query with clear evidence and stable tie handling.
Make repeat work cheap by retaining only explicitly bound, disposable session state.
No persistent secondary index.

**CHECK-003.**
Run C2 and the worked ranking case with different block sizes.
Independently enumerate similarities, exclusions, equal scores, self hits, two reflections and singletons.
Change a gallery revision and check that a warm cache cannot answer for a different gallery.
Simulate memory pressure, verify every candidate was considered and recover by releasing the session.

### SLICE-004 · Suggest groups that respect the owner's corrections

**G4 after G3.**
REQ-004 through REQ-006 and REQ-012.
DEC-004 through DEC-006.

Exercise incremental suggestions and reconciliation on anonymous supplied examples.
Return proposed membership, representative evidence and reasons for review.
Include ambiguous reflections, a bystander and known exclusions.
H decides whether to persist a result or ask the owner.

**CHECK-004.**
Run C3, an A–B–C conflict, an incorrect weak attachment and a duplicated burst.
Compare reconciled partitions across shuffled inputs with hand-labelled small graphs.
Verify replay with a corrected constraint changes only eligible proposals.
Never carry session-local assumptions to a new gallery.
On conflict return the reason and leave H's earlier state alone.

### SLICE-005 · Choose the accuracy profile

**G5 after G4 for the final comparison.**
Detector trials can start after G2 and retrieval trials after G3 on fixed inputs.
REQ-002 through REQ-005 and REQ-009.
DEC-009.

Apply the frozen comparison to the eligible configurations.
Test components independently, then the combined candidate.
A reviewer can feed approved labelled arrays directly without a live host.
Use a first-use reference and challenge cases when private evidence is unavailable.
Label the limits.
The actual archive claim remains due in H6 or the authorized H8 canary.

**CHECK-005.**
Run the scorer sanity case, unknown identities, rare guests and a reflection under changed lighting.
Compare first-page retrieval, missed queries, false positives per photo, review effort and peak resources, keeping denominators fixed.
Rerun G2–G4 on the winning combination.
Retain the single-model reference if added complexity fails the rule.

### SLICE-006 · Supply a pinned review-only build

**G6 after G5.**
All package obligations, especially REQ-008, REQ-009 and REQ-012.
No dependency on an H migration, release or review UI.

Build the Windows-compatible artifact from a native lock.
Supply the immutable package revision, artifact digest, supported runtime and dependency set, typed interface and examples, tested profile IDs and weight digests, calibration and precision settings, providers, rights and notice record, and known gaps.
Keep third-party assets outside the wheel unless explicitly cleared.
A local handoff requires no public release.
The consumer must use the exact unmodified artifact.

**CHECK-006.**
Run installed calls outside the source tree with offline access, no catalogue present and the approved local assets.
Check C1–C4 at the package boundary, an installed package with a missing runtime or model, a wrong model and an unsupported interface.
Confirm actual GPU placement for detection, recognition and exact search separately.
Inspect the distribution and logs for private data.
Only H5 tests absence of the entire package (C5).
A successful handoff unlocks H6 when H5 also passes.
On failure retain the last qualified artifact and disable the affected capability.

### SLICE-007 · Qualify unattended proposals independently

**G7 optional after G6.**
REQ-005, REQ-006 and REQ-009.
DEC-005, DEC-006 and DEC-009.
H7 is a separate metadata feature.

Test automatic placement against the frozen review-only reference, including difficult known identities, new guests and unseen appearances.
No automatic decision becomes active merely because this comparison succeeds.

**CHECK-007.**
Include a wrong attachment with zero explicit merges and verify refusal.
With synthetic scores 0.801 and 0.799, a threshold of 0.800 and a required margin of 0.05, expect review.
The second person still counts.
These numbers test the rule and are not defaults.
Measure coverage and uncertainty.
If a changed build or profile wins, repeat G6 for that candidate and H6 before proposing activation to the owner.
Otherwise stay in suggestion mode.

## Software selection and unresolved fit

Desk research on 30 December 2026 compared the sibling's manifest and callers, upstream repositories and model cards, registry releases and Windows wheels.
The search covered reusable local photo managers, facial checkpoints with landmarks, inference providers, geometry and grouping libraries, exact GPU search, codec orientation and backup support.
The installed GPU reported an RTX 4090, driver 621.47 and 24,564 MiB total memory.
The host and published artifacts were inspected.
Installation and execution remain unverified.

### First runtime trial

Start with the exact YuNet and SFace candidates below, subject to file-level eligibility.
Use the supported OpenCV path as a reference.
Inspect the same model inputs and outputs on the proposed GPU path before developing a separate adapter.
Choose one working profile for the owner.
Never require runtime or checkpoint selection at each import.

The initial Windows packaging question is concrete.
[CPython 3.15.3](https://www.python.org/downloads/release/python-3153/) matches the sibling's current floor.
The [PyTorch 2.16.0 CUDA 13.2 index](https://download.pytorch.org/whl/cu132/torch/) lists standard Windows x64 wheels for 3.15 and 3.14.
[ONNX Runtime GPU 1.32.0](https://pypi.org/project/onnxruntime-gpu/1.32.0/) lists them only through 3.14.
Package availability does not establish a working GPU backend.

1. Recheck the latest stable channel at adoption.
   Keep setup process-local and leave persistent environment settings unchanged.
   First check whether the pinned package can load lazily in an isolated test of the host environment.
   If the wheel gap remains, the smallest trial is an isolated CPython 3.14 environment for this package, subject to the workflow's version exception decision.
   Keep the host interpreter and pinned worker unchanged.
   Continue fixture and reference work independently.
   If isolation is necessary for actual use, prove a bounded local child with the same typed semantics, binary payloads, cancellation and no database handle in G1.
   Document its framing and deployment with the producer artifact before H6.
   A separate interpreter trial alone does not establish integration.
2. Run the actual detector and recognizer on the target machine.
   Inspect [CUDA provider configuration](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html) and [session profiling](https://onnxruntime.ai/docs/api/python/api_summary.html).
   Verify the expensive model operations ran on CUDA.
   A listed provider, GPU search alone or CPU fallback does not qualify GPU face detection.
   Compare displayed boxes, landmarks, vectors and retrieval with the reference.
3. If DLL compatibility, placement or parity fails, isolate the first failing model and keep the reference usable for diagnosis.
   Reopen only the unsupported runtime decision.
   Do not mask the problem by changing precision, the evaluation set or the sibling's interpreter.

### Reuse and residual work

- **Existing products.** [Immich 4.0.1](https://github.com/immich-app/immich/releases/tag/v4.0.1) documents [DBSCAN-derived grouping](https://docs.immich.app/features/facial-recognition/).
  Use its core and border distinction as a comparator.
  Adopting another photo server does not supply the required compute interface or verified reflection and correction semantics.
  Image Describer already covers source selection and captions.
  Do not fork either application.
- **Decode.**
  Image Describer already owns verified full-resolution decoding.
  Reuse its displayed pixels.
  The separate host plan records library and format checks.
  Revisit GPU decoding only after evidence of a bottleneck and agreement on equivalent geometry and rejection behavior.
- **Geometry.**
  Compare [SAHI 0.20.3](https://pypi.org/project/sahi/0.20.3/) slice generation and [ensemble-boxes 1.0.11](https://pypi.org/project/ensemble-boxes/1.0.11/) weighted fusion, both MIT candidates.
  Use supported windows and normalized box operations where compatible.
  A box-only result loses landmark membership.
  Require traceable detection associations, inverse coordinate transforms and keypoint fusion.
  Extend only the uncovered mapping or fusion step.
  Test adjacent subjects and an edge tile before adopting a default postprocessor.
- **Search.**
  Prefer [PyTorch matrix products](https://docs.pytorch.org/docs/stable/generated/torch.mm.html) and explicit tie handling because [top-k indices may vary on ties](https://docs.pytorch.org/docs/stable/generated/torch.topk.html).
  [FAISS 1.16.1 installation](https://github.com/facebookresearch/faiss/blob/v1.16.1/INSTALL.md) lists Linux GPU packages.
  Its CPU flat index is a possible exact comparator.
  An approximate service adds deployment cost and candidate loss without an established need.
- **Grouping.** [SciPy 1.18.1](https://pypi.org/project/scipy/1.18.1/) supplies sparse components and [average linkage](https://docs.scipy.org/doc/scipy/reference/generated/scipy.cluster.hierarchy.linkage.html).
  [Scikit-learn 1.10.0 DBSCAN](https://scikit-learn.org/stable/modules/generated/sklearn.cluster.DBSCAN.html) is a density baseline.
  Their BSD-family distributions require notice review.
  Neither operation alone checks every proposed union against persistent pair exclusions.
  Keep that decision, deterministic ordering, incremental reconciliation and review policy in the package.
  Verify constrained decisions against enumerated small partitions and unconstrained distances against SciPy.
- **Verification.**
  Use [pytest 9.2.0](https://pypi.org/project/pytest/9.2.0/) as a candidate for focused checks.
  Generate a native lock with [uv 0.14.0](https://pypi.org/project/uv/0.14.0/) or its refreshed stable successor.
  Keep the toolchain separate from shipped runtime dependencies.

### Checkpoint eligibility

Research-only terms are a real decision boundary for an ordinary personal album.
Do not infer permission from a project badge, nonpayment, file accessibility or the repository licence.
Evaluate every entry independently.
A restricted preferred model must never cause a silent substitution or a lower standard of proof.

| Candidate and primary evidence                                                                                                                                                                                                                                   | Proposed role and decision                                                                                                                                                                                                                                                                                                                                                                                                                      |
| ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| OpenCV Zoo [YuNet](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet) and [SFace](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_recognition_sface) | First reference candidates. The directories state MIT and Apache-2.0 respectively. Check `face_detection_yunet_2026may.onnx` and `face_recognition_sface_2021dec.onnx` with [OpenCV headless 5.1.0.95](https://pypi.org/project/opencv-python-headless/5.1.0.95/). Verify the dynamic input graph, five-point alignment, bundled libraries and large-face behavior. A CPU reference does not qualify GPU placement.                             |
| [InsightFace model packs](https://github.com/deepinsight/insightface/blob/master/python-package/docs/model_zoo.md) and [YOLO11Face v1.0.0](https://github.com/zjykzj/YOLO11Face/releases/tag/v1.0.0)                                                             | Target SCRFD-10GF with keypoints and `yolo11s-pose_widerface.pt`. InsightFace supplied models specify non-commercial research. Hold those weights, including related refiners, until rights cover this use. Verify YOLO checkpoint rights, WIDER FACE terms, upstream training and export dependencies separately. The generic body-pose checkpoint is invalid.                                                                                 |
| [CVLface ViT-B KP-RPE](https://huggingface.co/minchul/cvlface_adaface_vit_base_kprpe_webface12m) and [AdaFace](https://github.com/mk-minchul/AdaFace/blob/master/LICENSE)                                                                                        | Preferred recognition comparison. The former refers to training data terms and expects landmark input. The latter specifies non-commercial research for free pretrained models. Hold affected weights pending applicable permission. Test [AuraFace-v1](https://huggingface.co/fal/AuraFace-v1) as an alternate only after independently verifying the selected file and provenance. Do not load an entire bundle on the strength of its label. |
| [OFIQ 1.2.1](https://github.com/BSI-OFIQ/OFIQ-Project/blob/v1.2.1/LICENSE.md), [eDifFIQA](https://github.com/LSIbabnikz/eDifFIQA) and [6DRepNet](https://github.com/thohemp/6DRepNet)                                                                            | Optional quality and pose comparisons. OFIQ separates model licences from source. Require exact artifacts, input contracts and Windows qualification for each. Reject a gate that suppresses good profile or low-light matches without reducing identity errors. Defer anti-spoofing and generic vision models unless measured false positives justify them.                                                                                    |

Review actual files, bundled native libraries, model and training-data terms, notices and redistribution obligations before use.
Torch includes multiple notices, ONNX Runtime uses MIT and CUDA has separate vendor terms.
Keep third-party assets outside the public source tree.
No artifact is cleared by inclusion here.
Refresh the assessment when the version, intended use or distribution changes.
Do not repeat it for an unchanged import.

## Verification and release handoff

The maintainer records the package revision, exact artifact, fixture identities, effective profiles, platform and provider evidence.
Test numerical behavior with hand-computed expectations and released reference transforms.
Test actual GPU placement and resource use with the real installed runtime.
Keep private evaluation and licensed weights out of public CI.
A fixture provider proves no recognition or performance claim.

Independent assurance before release covers the affected R2 decisions.
Challenge numeric parity, exclusions, dataset separation, privacy and optional-runtime failures.
Reuse unchanged evidence.
The host verifies file selection, schema, recovery, CLI and display behavior.
Neither side may count the other's simulated exercise as installed integration.

If H6 rejects an artifact, reproduce against the agreed fixture and fix the owning implementation.
Never patch a vendored wheel in Image Describer.
Rebuild, re-pin and repeat affected checks.
Reject an unqualified backend while leaving caption work, backup and review of existing entries available.
Only H8 may govern an authorized live cutover.
No private catalogue access, repository publication or deployment is implied by plan delivery.
