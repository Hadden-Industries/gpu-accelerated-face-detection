# GPU-accelerated face detection and identity grouping

**Implementation plan · 30 December 2026 · Proposed baseline · Personal use only**

The goal is to find a person across a private photo archive on a Windows workstation with an RTX 4090.
A good result retrieves difficult photos without mixing two people into one album.
Preserve a clear way to correct mistakes and keep those corrections through every rebuild.

**First action after acceptance.**
Qualify a local, end-to-end comparison on a small, approved fixture set.
A clear portrait, a reflected duplicate, two different people together, a distant face and an empty scene must reach the actual result reader.
Check that the same caller refuses a changed original and an unapproved model.
The first experiment can disprove the proposed stack before anyone builds a catalogue around it.

**Recommended direction.**
Test the maximum-accuracy architecture from *GPU Face Detection and Clustering* with original-resolution tiles, complementary detectors, landmark-aware recognition, exact search and constrained grouping.
Make reflection handling a first-class decision.
Compare every extra model with the strongest eligible single model.
Personal use is the only intended workflow.
Some published weights specify research use, so keep the architecture independent of any particular checkpoint.

**Publication boundary.**
This project is licensed under the [GNU Affero General Public License](../../LICENSE), version 3 only (`AGPL-3.0-only`).
Personal use describes the deployment target.
It adds no restriction to that licence.
Third-party components retain their own terms.
This public plan contains no archive samples, private document links, identity labels, weights or private evaluation results.

[Scope](#status-and-scope) · [Acceptance criteria](#requirements-and-acceptance) · [Architecture](#architecture-and-ownership) · [Software selection](#software-selection-and-unresolved-fit) · [Quality scenarios](#quality-scenarios) · [Delivery sequence](#delivery-sequence) · [Release](#verification-and-release-handoff)

## Status and scope

The owner requested accuracy first, personal use only, a public AGPL-3.0-only project and a plan before implementation.
This revision proposes the engineering decisions below.
Committing it records the proposal.
It grants no implementation, model acquisition, private corpus processing, installation or deployment authority.

Use the HISEW methodology directly.
The planning reference is `software-engineering-workflow` at `2970145d84b757a07206d6b9802eefde093fbefc`, including the planning guidance, risk routes, engineering principles and software selection.
No workflow engine, registration or managed execution is needed for this plan.

| Risk decision      | Basis and consequence                                                                                                                                                                                                                                                                                     |
| ------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Route and owner    | R2 for the proposed product. The archive owner accepts the exact requirements and release trade-offs. The package maintainer owns delivery and integration evidence.                                                                                                                                      |
| Exposure           | Face vectors, inferred associations and corrections persist across sessions. A false merge can contaminate many results. Native codecs and model loading introduce trust boundaries. No consequential decisions about people, external users or live identification are in scope.                         |
| Recovery           | Derived results are rebuildable from authorized sources. Human decisions need a tested restore path. Disclosure of private data cannot be reversed by a code rollback.                                                                                                                                    |
| Required assurance | Before implementation, record the accepted revision and amendments. Before use, require independent verification of the affected requirements, privacy and native-input review, statistical review of grouping claims, and a restoration exercise. Resolve unclear third-party terms before affected use. |
| Autonomy           | Routine engineering inside an accepted slice may proceed under its own authority. Stop the affected path for changed data exposure, loss of a correction, new spending, uncertain rights, or a proposed relaxation of accuracy or admission rules.                                                        |
| Immediate limits   | The new repository began on an unborn `main` with no source, runner, previous schema, deployed release or local quality configuration. No baseline model score or GPU timing exists. The first discovery slice is technically specified. Later choices depend on its evidence.                            |

**In scope** are a standalone Python library, a local command-line interface, still-image ingestion, detection, quality assessment, similarity search, anonymous grouping, review, correction, export of local results and recovery.
Deliver one user journey from selected originals to inspectable groups.
Preserve singletons and let the owner find a specific photo even when no identity can be assigned.

**Outside this delivery** are a hosted service, employee or public identification, live camera feeds, video tracking, training on the collection, reverse image searches, automatic names, cloud inference, direct edits to photos, EXIF writes, and changes to Image Describer or its provider worker.
An optional future host adapter needs a separate change in that repository.
Do not start a parallel UI, database service or commercial model profile.

### Evidence and intended outcomes

The source observations are from an earlier read-only inspection of a combined Image Describer catalogue.
One latest description per original avoids counting repeated descriptions as photographs.
Descriptions suggest frequent close portraits, mirror selfies, phone occlusion, groups, crowds, stage lighting, glasses and profiles.
Some descriptions explicitly mention a person appearing twice.
Available dimension pairs show that originals frequently retain much more detail than caption JPEGs.
These observations guide sampling.
Captions, approximate subject boxes, counts and names are unsuitable as identity labels.
Exact counts and private examples stay outside Git.

| Driver and confidence                                                                                               | Outcome for the owner                                                                                      | How the owner evaluates it                                                                                                                                                           |
| ------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| MOT-001. High confidence that shrinking originals loses pixels. The number of recoverable faces is unknown.         | OUT-001. Retrieve more genuinely visible faces, including those near tile borders and in groups.           | Compare matched detections on the same held-out originals at a fixed false-positive budget. Inspect small-face and large-portrait misses separately. Review at each detector change. |
| MOT-002. Multiple depictions occur. The frequency of actual mistaken merges and splits is unknown.                  | OUT-002. Keep distinct people separate and recognize the same person across reflections, poses and dates.  | Compare identity errors and usable coverage at a frozen gallery size on each model or policy candidate. Check rare guests as well as frequent subjects.                              |
| MOT-003. Sensitive associations can persist beyond the source session. A rebuild could lose hours of manual review. | OUT-003. Keep data local, make decisions inspectable and preserve corrections across imports and upgrades. | Review disclosure tests, correction replay, recovery and local review effort before each promotion and after the first real import.                                                  |

Doing nothing preserves the existing caption workflow and costs no additional review effort.
It leaves no verified cross-photo identity index.
People depicted in the archive bear the cost of errors and disclosure.
Prefer a withheld suggestion over an unsubstantiated assertion.
An empty result for every photo fails the retrieval goal.

## Requirements and acceptance

All acceptance criteria below are proposed.
The owner judges outcomes against the frozen evaluation protocol.
Slice checks identify who produces the observations and what evidence can overturn a decision.

| Requirement                                                                      | Acceptance criterion                                                                                                                                                                                                    | Decision and proof                       |
| -------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------- |
| REQ-001 · OUT-001. Analyze authorized original bytes in displayed coordinates.   | AC-001. Identical bytes under two occurrences reuse computation and retain both references. Replaced bytes are refused. Displayed corners, face boxes and crop agree across orientation fixtures.                       | DEC-001, QA-001, SLICE-001 and SLICE-003 |
| REQ-002 · OUT-001. Recover small and large faces without multiplying detections. | AC-002. A seam face yields one detection, two close faces stay distinct, and the detector qualifies against the global baseline at matched precision. Report missed and spurious detections in every stratum.           | DEC-002, QA-002, SLICE-002 and SLICE-004 |
| REQ-003 · OUT-002. Compare only compatible face representations.                 | AC-003. Reproduce upstream reference crops and vectors within frozen tolerances. Reject missing or incompatible inputs. A second encoder must demonstrate incremental value.                                            | DEC-003, QA-003, SLICE-005               |
| REQ-004 · OUT-002. Return exact candidates for the selected embedding space.     | AC-004. All eligible candidates and ranked ties agree with an exhaustive independent reference under the specified tie protocol. A stale snapshot cannot answer as current.                                             | DEC-004, QA-004, SLICE-006               |
| REQ-005 · OUT-002. Prevent incorrect identity propagation.                       | AC-005. No active separation is violated, including transitively. Reflections can share an identity. Weak evidence cannot join groups. Shuffling input preserves the reconciled partition.                              | DEC-005, QA-005, SLICE-007               |
| REQ-006 · OUT-002 and OUT-003. Put the owner in control.                         | AC-006. Confirm, reject, split, merge, defer and undo survive restart and reconciliation. Conflicts reach review without silently moving a locked face. No name is inferred.                                            | DEC-006, QA-006, SLICE-008               |
| REQ-007 · OUT-003. Recover without corrupting visible state.                     | AC-007. Failure before or after publication leaves a complete old or new snapshot. Resumption yields the same assignments as uninterrupted processing. A restored store retains decisions.                              | DEC-007, QA-007, SLICE-003 and SLICE-009 |
| REQ-008 · OUT-003. Process locally using eligible artifacts.                     | AC-008. Offline use succeeds with approved installed assets and no outbound requests. Missing, changed or ineligible models fail before execution. No private content reaches public artifacts or ordinary diagnostics. | DEC-008, QA-008, SLICE-001 and SLICE-010 |
| REQ-009 · OUT-001 and OUT-002. Select by measured archive accuracy.              | AC-009. The frozen candidate meets the release rule on untouched labels with coverage and uncertainty reported. No gain may be claimed from skipped inputs or a changed denominator.                                    | DEC-009, QA-009, SLICE-002 and SLICE-010 |

## Architecture and ownership

The proposed path is **verified original → upright pixels → face observations → aligned crops → model-specific vectors → candidate matches → constrained groups → owner review**.
Keep the durable evidence at each boundary separate from the current conclusion.
A face observation records a depiction.
A person represents an identity.
Several observations of one person can belong to one photograph.

### DEC-001. Start from the original

The standalone caller selects files under an explicit local source root.
Pin the opened file, check identity and size before and after reading, hash the bytes actually consumed and reject replacement, redirection outside the authorized source or a stale expected digest.
Keep occurrence identity separate from content SHA-256.
A moved file can be relinked after verification.
Never infer that a missing source was deliberately removed.

Decode ordinary JPEG, PNG and primary SDR HEIC/HEIF first.
Normalize to upright, color-managed sRGB once.
Apply EXIF transforms 1–8 for ordinary images.
Respect HEIF primary-item crop, rotation and reflection already applied by the decoder.
Record original orientation, effective transform, displayed dimensions and decoder version.
Define floating-point half-open boxes in upright pixel coordinates.
Preserve the inverse crop, resize, padding, tile and flip transforms.
Reject non-finite, inverted or irrecoverably out-of-bounds geometry.

Treat malformed files, excessive decoded allocation, unsupported color profiles, unqualified HDR, ambiguous multi-image inputs, animated images and RAW as explicit outcomes.
Preserve an inventory for later format qualification.
Never substitute a thumbnail, caption JPEG or the first frame silently.
Use independent corner markers and a trusted viewer to settle transform discrepancies before adding a format.

### Future consumer boundary

Image Describer was inspected at `ee75a7f98e02a917ad662ee0e136c3a9b2dfc44e`.
The following references are relative to that checkout.
Its interfaces are evidence of existing responsibilities, not imports for this package.

- `src/image_describer/scan_metadata.py` and `prepared_files.py` own content hashing and reviewed occurrences.
  A future adapter must invoke the host's supported original reader.
  A replaced file with the same name must still be refused before bytes reach inference.
  Never reopen the path after host validation.
- `src/image_describer/renditions.py` and `heif.py` distinguish displayed pixels from resized copies.
  Accept either verified original bytes or a separately qualified, explicitly upright lossless input.
  Never apply the host transform twice.
  Carry the host's unsupported HDR refusal through the caller.
- `src/image_describer/prompts/album-v1.txt` and `prompts/L.txt` require verified image-specific context for names.
  An anonymous group or a locally entered display name grants no permission to alter a caption or send data to a provider.
- `docs/catalogue-format.md` describes a distinct recovery boundary.
  The host retains its catalogue, source authority, consent, captions and receipts.
  The face package owns private observations and corrections.
  Exchange opaque occurrence IDs, digests, snapshot version and display coordinates through a versioned result.
  The host may keep a reference and presentation cache.
  Neither project should edit the other's database.

One package service owns admission after the caller has authorized the source.
CLI import, search, reprocessing and any later adapter use the same preprocessing, decision and correction contracts.
Keep host-specific source checks with the host.
Compare shared fixtures across projects if both decode independently.
Changes to a host refusal, orientation or naming rule trigger a consumer review before integration.

### DEC-002. Compare complementary detection passes

1. Establish a single-detector global baseline.
   Include a smaller global scale for very large close-ups if the detector has a limited effective face-size range.
   A 1600-pixel long edge alone can still miss a face filling the frame.
2. Compare global detection with native 1280 × 1280 tiles at 20% overlap for long edges over 1600 pixels.
   Shift the final window to the boundary, deduplicate identical windows and map every point back to the full frame.
   Check odd dimensions, panoramas and the exact switching boundary.
3. Test the paper's SCRFD-10GF landmark checkpoint and face-trained YOLO11s-pose together only when eligible.
   Keep per-pass source, raw score and calibration.
   Compare ordinary suppression with calibrated weighted boxes fusion.
   Merge compatible landmarks only after restoring left/right indices.
   Adjacent people, weak tile edges and correlated duplicates must be represented in calibration.
4. Evaluate a mirrored global pass independently of recognition flips.
   Retain the simplest configuration meeting the accuracy rule.
   Neither detector agreement nor overlapping tiles count as independent observations of a person.

### DEC-003. Preserve evidence through alignment and recognition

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
A standalone encoder has its own calibrated space and thresholds.

Record face size, eye separation, blur, occlusion, exposure, pose and quality independently of detection confidence.
Compare learned quality and pose models with simple measured cues.
Use these signals to route uncertain faces and select useful exemplars.
Screens, prints, posters, artwork and reflections merit context flags.
A photograph of a print can be a valid archive photo.
No liveness score alone can discard it.

### DEC-004. Search exhaustively within a versioned snapshot

Build a compact matrix for the active embedding space.
Use chunked FP32 CUDA matrix multiplication with reduced-precision paths disabled.
Index rows by stable observation ID.
Compare against exhaustive CPU float64 dot products of the same stored vectors.
Define a numeric guard band from measured parity before freezing the comparator.
Re-evaluate threshold and ranking boundaries inside that band using the reference.
Break genuine ties by stable ID.
A GPU top-k alone can lose boundary ties.
Exclude self matches and reduce multiple prototypes to distinct people before measuring the runner-up margin.

Differentiate exact vector search from correct identity recognition.
Exactness concerns the requested search over eligible rows.
A truncated neighbor graph is still a modeling choice.
Measure candidate loss independently of later merge errors.

Let N be observations, D vector width, B query rows and C gallery rows per tile.
One FP32 matrix costs 4ND bytes.
A score tile costs 4BC bytes before workspace.
A million 1024-dimensional vectors occupy about 3.81 GiB before models and copies.
Exhaustive graph discovery performs order N²D work.
Block both axes and reduce as tiles finish.
Never allocate a full archive score matrix.
Bound resident decoded pixels, tiles, staging queues, model workspaces, result buffers and simultaneous readers separately.
Monitor the largest connected component and edge spill volume because a sparse search can still produce a dense component.

Derive batch sizes from free device memory measured with the desktop active and from host RAM and disk headroom.
On memory pressure release intermediates, reduce the batch and retry the same work with bounded attempts.
If one item still cannot run, pause with a recoverable reason.
Never truncate the gallery, silently lower precision or count skipped faces as successful.
Compare cold startup, initial import, unchanged re-import and a single addition.
Report completed work, wall time, peak RAM, VRAM and disk, including index construction and publication.
Speed breaks an accuracy tie.

### DEC-005. Constrain grouping at both assignment and merge

**Evidence tiers.**
A core face may seed a group.
An attach-only face may join one passing group and cannot act as a prototype, graph bridge or vote for another assignment.
A withheld observation remains inspectable with a reason.
Keep the distinction between a poor image of a person and a rejected non-face.
Re-evaluate quality under a new policy without deleting observations.

**Co-occurrence.**
After detection deduplication, record pairwise evidence within each image.
Two independently observed distinct subjects in an ordinary scene are separation evidence.
If a mirror, display, collage, print or repeated depiction is plausible, withhold automatic separation for the affected pair.
Never infer sameness merely from the presence of a mirror.
A third distinct person in that frame can still be separated.
Route unclear cases to review.
Where no reliable distinction exists, withhold automatic co-assignment too.
Model-derived exclusions are revisable.
An owner-confirmed separation persists until explicitly corrected.

**Loop A, incremental import.**
Retain several real core examples per person across poses and reliable dates.
Evaluate 3–12 medoids where support permits, with fewer for sparse identities.
Do not treat adjacent burst frames as independent support.
Compare a new face to compatible prototypes.
Auto-assign only after all constraints, calibrated score, adequate support and margin over a different identity pass.
A missing runner-up alone cannot establish certainty.
Queue borderline results and leave poor matches searchable.
Never merge two existing people from one incremental match.

**Loop B, reconciliation.**
After bulk import or on explicit refresh, freeze the inputs and rebuild with stable traversal and tie-breaking.
Use exact neighbors of eligible cores, mutual neighborhoods and shared-neighbor overlap to nominate components.
Compare the paper's k of 40–80 against smaller values and the actual cohort size.
Measure loss for rare subjects.
Connectedness only nominates candidates.
Within components, merge the strongest eligible pair by average cross-cluster similarity computed over all core pairs, including non-neighbor pairs.
Check every proposed union against all cross-group exclusions and locked evidence.
Reject a chain A–B–C if A and C must stay apart.
Handle confirmed same-person links first and surface contradictory closures without partially applying them.

Attach weaker faces only after cores settle.
Compare old and new groups through stable evidence.
Preserve confirmed IDs, surface ambiguous remapping and review large cross-era jumps.
Dates may guide example selection but folder dates and missing EXIF cannot prove identity.
Three distinct supporting originals is a proposed album display threshold.
Keep smaller groups available.
Require equivalent reconciled partitions across import orders, allowing temporary incremental differences and harmless ID permutations for unnamed groups.

### DEC-006. Make correction the shortest safe path

A local reader shows the selected face in context, proposed examples, conflicting evidence and an explanation such as “possible reflection” or “two similar candidates”.
A command-line review can open a private, local comparison view with ephemeral crops.
It must also expose keyboard actions, ordered text descriptions of positions, explicit choices and readable outcomes without relying on color.
No upload or shared report is needed.
Offer defer and skip repeated unresolved prompts until evidence changes.

Confirm an assignment, reject a proposed identity, mark a repeated depiction, split selected faces, merge groups or undo a specific correction.
Preview affected faces and conflicts before bulk edits.
Require the current snapshot and decision revision on submission.
A stale action refreshes without writing.
Commit changes atomically with a unique request ID.
Replay returns the original outcome.
Reject reuse with different content.
Store durable positive and negative evidence separately from computed assignments.
A later owner correction explicitly supersedes earlier evidence and triggers affected reconciliation.
Never use last-writer-wins for two incompatible locks.

### DEC-007. Keep the private store recoverable

Use a package-owned SQLite database on a local disk with foreign keys, transactional updates, WAL and a single writer.
Keep immutable FP32 vector blobs in the database initially for one backup boundary.
Rebuild GPU matrices on demand.
Move to a separate mapped store only if measured startup or storage justifies the extra atomicity and recovery work.
SQLite transactions alone would not commit external files.

| Durable concept            | Required identity and validity                                                                                                                                                                |
| -------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Source and occurrence      | Content digest, displayed dimensions, decode profile, occurrence ID and authorized source reference. One digest may have many occurrences.                                                    |
| Observation                | Stable observation ID, asset, detector run, geometry, landmarks, quality signals and tier. A new detector produces a new observation set.                                                     |
| Embedding space and vector | Weight and preprocessing digests, dimension, numeric mode, combination rule, observation and vector checksum. Thresholds belong to a separately versioned scoring policy bound to that space. |
| Person and decision        | Stable person ID, evidence references, action, actor class, reason, superseded event and revision. Keep optional display names local.                                                         |
| Derived generation         | Frozen source inventory, observation set, embedding space, score policy, decision revision, candidate graph, prototypes, assignments and review state.                                        |
| Job and active pointer     | Idempotent input identity, stage outcome, resumable cursor, validation counts and current published generation. A checkpoint never implies publication.                                       |

**Compatibility example.**
Schema 1 permits an unknown capture date.
A missing date contributes no chronology.
A new optional field may be ignored only when it cannot change the reader's decision.
A new tier, incompatible embedding dimension or newer required schema blocks interpretation.
An old binary must refuse a newer writable schema before modifying it.
This is a new store with no imported identity truth or in-place migration from Image Describer.

**Publication.**
Stage results by generation.
Commit completed item records and checkpoints together.
On restart verify hashes and resume only incomplete work with identical inputs.
Reconcile inventory to completed, explicitly declined, failed and pending occurrences.
A valid zero-face result is a completed item.
Never mislabel failed decode as no faces.
Validate vector lengths, references, constraints and counts.
Compare the source and decision revisions again inside the publication transaction.
If either changed, rebase or recompute affected work before switching the active pointer.
Existing readers finish on their snapshot.
On an uncertain commit, read the pointer and request ID before retrying.

**Local export.**
On explicit request, export only the active authorized snapshot as versioned UTF-8 JSON.
Include generation and schema identifiers, opaque occurrence and anonymous group references, upright dimensions, boxes, assignment status and reason codes.
Omit names, paths, source digests, crops, vectors and decision history.
Require a new file under a private, approved export directory.
Reject redirected, public, synchronized or existing destinations.
Validate the decision and removal revisions again before atomically publishing, discard incomplete output and record managed exports privately.
Invalidate affected managed copies on forgetting.
Explain that independently moved or copied files cannot be recalled.

**Invalidation.**
A label correction invalidates affected assignments, prompts and prototypes.
A scoring change rebuilds decisions from compatible vectors.
A model change creates a parallel space.
A decode or detection change requires geometric reconciliation and review of ambiguous old-to-new links.
Carry over locks only on verified correspondences.
Keep unresolved evidence visible.
Do not copy identity by array position or nearest box alone.

**Recovery and removal.**
Before migration or broad backfill, create a consistent backup with the SQLite backup API.
Restore to a new location, check integrity and foreign keys, compare decisions and read representative results before proceeding.
Rebuild on a copy and retain the prior generation until validation.
Roll back by switching to a compatible previous generation only if it includes later corrections and removals.
Otherwise replay them into a verified restored copy or hold read-only for a forward fix.
Never restore an older backup over newer unique decisions.

Removing an occurrence preserves other references.
An explicit forget operation identifies affected vectors, previews, groups, decisions, exports and backup implications before confirmation.
Invalidate affected snapshots and prevent resurrection on restore using a separately preserved removal record.
Remove private derivatives when no authorized reference remains.
Explain any retained backup copies and expiry to the owner.
Never claim immediate forensic erasure or delete original photos.
Clean only owned, unreferenced staging after readers release it.

Keep a monotonically numbered removal journal and its current high-water mark outside replaceable generation backups, in owner-restricted storage.
Commit the removal intent before invalidating readers.
Check the latest authoritative mark on every open, read and export.
A pending removal fences affected data immediately, including cached results and long-lived readers.
Resume an interrupted purge idempotently.
Before restored data becomes visible, verify the journal belongs to this library, covers every sequence through the current mark and reconciles with the restored generation.
Never infer freshness from the backup alone.
If the current authority is unavailable, stale or incomplete, quarantine the restore and block reads, exports and promotion until reconciled with an independent current record.
When recovery is impossible, offer a fresh store from explicitly reselected originals, preserving the quarantined copy for the owner's decision.

### DEC-008. Keep model execution and private data separate from publication

Use a local application-data directory outside Git and synchronized folders, with user-restricted access.
Do not store private material in test snapshots, CI artifacts, crash uploads, Git LFS, model caches or temporary shared directories.
Ordinary logs contain stage names, counts, durations, version IDs and bounded reason codes.
Even hashes of original photos, full paths and face IDs stay out of public diagnostics.
Private labels, vectors, crops and correction logs are sensitive.
Protect backups to the same standard.
Check OS access controls and storage protection before a real import.
A compromised logged-in account remains a residual risk.

Separate acquisition from inference.
Require an explicit, reviewed manifest with origin, revision, file digest, permitted use, runtime, input contract, output shape, notices and calibration identity.
Disable automatic downloads, remote code loading and untrusted object deserialization.
Load only vetted data formats through approved runtimes.
Verify artifacts before parsing.
Limit decoder expansion and validate native model outputs.
Test offline with network access denied and observe attempted connections.
No external API or paid subscription is required.
Keep CUDA and codec setup isolated to the application or child process.
Do not modify persistent environment variables or shell profiles.

### DEC-009. Choose the most accurate eligible configuration

The following protocol decides the winner.
Published scores and memory estimates from the research document motivate experiments only.

1. **Construct a private reference album.**
   Start with a manageable pilot.
   Aim for roughly 1,000–2,000 originals for comparative evaluation if labels and coverage permit.
   Draw a representative sample and a separately reported challenge set.
   Include front and profile portraits, reflections, phones, multiple people, similar-looking people, repeated appearances, crowds, stage lighting, dark backgrounds, eyewear, blur, heavily cropped faces, printed depictions and true negatives.
   Include known same-person pairs across different events.
   Never treat a caption that omits a face as a negative.
2. **Annotate independently.**
   Before viewing predictions, mark visible face boxes, ambiguity, same-person relationships, distinct co-occurrences, repeated depictions and exclusions using pseudonymous IDs.
   Recheck disputed cases in a separate pass.
   Keep unresolved labels out of identity truth and report their counts.
   Preserve genuinely unidentifiable faces for detection scoring.
   Keep private data local even during review.
3. **Prevent leakage.**
   Group byte duplicates, crops, edits and bursts by source event.
   Separate calibration and final evaluation by event and near-duplicate family.
   Reserve identities absent from the enrollment gallery for unknown-person tests.
   Include known identities across different sessions for genuine retrieval.
   Freeze partitions, gallery size, exclusions, comparator and metric definitions before selection.
   Do not tune against the final test.
   If it drives a redesign, obtain a fresh holdout.
4. **Score detection.**
   Use independent one-to-one ground-truth matching at IoU 0.50 and report sensitivity at 0.75.
   Count duplicate boxes as false positives.
   Compare recall at a frozen false-positives-per-photo budget derived from the reference run.
   Break down by original face size, pose, illumination, source format and reflection status.
   Report missed photos and unsupported inputs separately from model misses.
5. **Score recognition and grouping.**
   Measure genuine misses, false matches and wrong-person assignments at the actual gallery size.
   Report top-candidate recall, unknown-person false identifications, pairwise and B-cubed precision/recall/F1, macro identity F1 with one-to-one cluster matching, mixed groups, split identities, coverage, abstentions and reviews per 100 originals.
   Count rejected and missed true faces in end-to-end retrieval.
   Report both detection-conditioned and end-to-end results.
   Score before owner correction to avoid crediting the model for manual work.
6. **Choose operating points.**
   On calibration data compare a global single-model reference, tiling, detector fusion, alignment refinement, flip augmentation, individual encoders, weighted fusion, quality routing and constrained clustering.
   Change one factor at a time where possible.
   Compare eligible equivalents when a named checkpoint is unavailable.
   Freeze thresholds for auto-assign, review, ambiguity margin, merge and weak attachment separately.
   Use score distributions for each embedding space.
   Never reuse a published cosine threshold or infer one-to-many risk from one-to-one accuracy alone.

**Promotion rule.**
First require every hard invariant.
Choose the candidate with fewest wrong-person merges at no lower correct-assignment coverage than the eligible reference, then maximize detection recall at matched false-positive cost and identity recall, then minimize review burden.
Compare paired outcomes with uncertainty intervals resampled by independent event and identity, alongside raw error counts and denominators.
Inspect rare-person and challenge regressions separately.
If a more complex candidate shows no credible gain, retain the simpler eligible reference.
A zero-assignment reference cannot qualify as a useful baseline.

For unattended grouping, require no observed automatic placement of distinct people together in the frozen release set and adequate evidence for the owner's intended operating point.
Count wrong incremental assignments, weak attachments, graph unions and group merges separately.
Any one fails this gate, even when no two pre-existing groups were merged.
Zero observed errors do not establish a population error rate.
Report uncertainty and do not claim a one-in-100,000 rate from a small album or correlated pairs.
If support is insufficient, performance trades precision against coverage, or the album fails a safety case, keep affected actions as review suggestions.
Present measured alternatives to the owner before relaxing the rule.
Search and manual review remain useful independently.

## Software selection and unresolved fit

Desk research on 30 December 2026 compared the sibling's manifest and callers, upstream repositories and model cards, registry releases and Windows wheels.
The search covered reusable local photo managers, facial checkpoints with landmarks, inference providers, geometry and grouping libraries, exact GPU search, codec orientation and backup support.
The installed GPU reported an RTX 4090, driver 621.47 and 24,564 MiB total memory.
These facts establish a target, not a passed runtime check.

### Reuse and residual work

- **Existing products.** [Immich 4.0.1](https://github.com/immich-app/immich/releases/tag/v4.0.1) documents [DBSCAN-derived grouping](https://docs.immich.app/features/facial-recognition/).
  Use its core and border distinction as a comparator.
  Adopting another photo server does not supply the required standalone caller or verified reflection and correction semantics.
  Image Describer already covers source selection and captions.
  Do not fork either application.
- **Runtime.**
  Target the latest stable [CPython 3.15.3](https://www.python.org/downloads/release/python-3153/) on Windows x64, matching the inspected sibling floor.
  Compare [PyTorch 2.16.0 CUDA 13.2 wheels](https://download.pytorch.org/whl/cu132/torch/) and [ONNX Runtime GPU 1.32.0](https://pypi.org/project/onnxruntime-gpu/1.32.0/) for their respective native formats.
  The former lists a CPython 3.15 Windows wheel.
  The latter lists Windows wheels through 3.14 at inspection.
  No passing shared environment is established.
  Refresh first.
  Prefer a single current environment if supported.
  Otherwise qualify a separately installed local inference process with an explicitly accepted interpreter exception, or a supported native runtime binding.
  Never downgrade the host or disguise CPU inference.
  Inspect [CUDA provider requirements](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html), exact DLL loads, node placement and numerical parity.
  Torch has multiple bundled notices, ORT uses MIT and the CUDA runtime has separate terms.
- **Decode.**
  Reuse [Pillow 13.0.0](https://pypi.org/project/pillow/13.0.0/) and [pillow-heif 1.9.0](https://pypi.org/project/pillow-heif/1.9.0/) as the reference.
  Check [orientation behavior](https://pillow-heif.readthedocs.io/en/latest/workaround-orientation.html) and [libheif terms](https://github.com/strukturag/libheif/blob/master/COPYING) separately from the MIT-CMU and BSD wrapper licences.
  Compare [nvImageCodec CUDA 13](https://pypi.org/project/nvidia-nvimgcodec-cu13/0.10.1.12/) only if real decode work justifies it and output parity holds.
  Review bundled codec and vendor terms first.
  Do not force GPU decoding to satisfy a GPU inference requirement.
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
- **Persistence and verification.**
  Prefer the Python [SQLite backup API](https://docs.python.org/3/library/sqlite3.html#sqlite3.Connection.backup), [SQLite WAL](https://sqlite.org/wal.html) on local storage and [pytest 9.2.0](https://pypi.org/project/pytest/9.2.0/) for focused checks.
  No external vector database is warranted for a single writer.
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

**Status.**
The comparison identifies supported operations and gaps.
No external binary, weight or transitive dependency is adopted, installed, executed or cleared by this document.
At each slice refresh upstream stable or applicable LTS releases, exclude withdrawn and prerelease builds, pin exact sources and digests, inspect all riders, training-data conditions, patent and codec restrictions, fees, network behavior, redistributability, notices and source obligations.
Record the evidence and decision for the actual deployment.
A moving source link is a discovery reference.
Unknown rights block that artifact.
Reopen when the artifact, use or distribution changes.
No private images or biometric vectors belong in a public release.

## Quality scenarios

The maintainer produces the checks.
The archive owner accepts accuracy, usability and exposure decisions.
An independent verifier challenges the evidence before promotion.
Hard conditions apply even to an experimental import.
Comparative objectives govern selection among otherwise eligible candidates.

| Scenario             | Stimulus, environment and required response                                                                 | Measure, proof and operational signal                                                                                                                                                |
| -------------------- | ----------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| QA-001 · hard        | A caller imports rotated JPEGs and mirrored HEIFs, then replaces one original during a read.                | Independent corner markers and crop overlays agree for every supported transform. Zero accepted replacements. Observe format and refusal counts.                                     |
| QA-002 · comparative | A group crosses a tile seam and a large close-up spans several tiles in the same workload.                  | One-to-one annotation results, per-size recall, false positives and duplicate detections under AC-002. Monitor detections per pass and unusual duplicate rates.                      |
| QA-003 · hard        | An encoder receives swapped channels, mirrored landmarks, missing keypoints or a vector from another space. | Review upstream reference outputs and deliberate negative controls. Zero mixed-space scores. Record model-contract failure counts.                                                   |
| QA-004 · hard        | The desktop takes GPU memory during a high-volume search, with ties across chunk boundaries.                | Exhaustive oracle agrees after smaller batches or an explicit pause. Zero omitted rows. Record peak memory, blocks, retries and completed queries.                                   |
| QA-005 · hard        | A weak face links two lookalikes, a mirror repeats one person and a third appears beside them.              | Hand-labelled partitions and all import permutations on tiny fixtures. Zero forbidden unions, zero weak bridges and no forced split of the reflection. Count conflicts.              |
| QA-006 · hard        | The owner corrects an identity while a prior suggestion or rebuild is open.                                 | A stale action cannot overwrite the correction. Replayed actions apply once. Verify keyboard completion, pending conflicts, undo and restart.                                        |
| QA-007 · hard        | A crash, disk-full condition or interrupted migration occurs around publication.                            | Fault injection and an actual restore show one coherent visible generation, reconciled inventory and zero lost confirmed decisions. Record generation age and pending work locally.  |
| QA-008 · hard        | An offline run encounters a changed checkpoint, invalid file or absent runtime.                             | Zero model execution with failed admission, unexpected network attempts or sensitive diagnostic fields. Inspect the built artifact and negative-path logs.                           |
| QA-009 · comparative | A larger ensemble improves average scores but merges one rare guest or abstains more.                       | Use the frozen paired evaluation and DEC-009. Expose errors and coverage by stratum. Do not promote from aggregate F1 alone. Monitor corrections and review effort as drift signals. |

## Delivery sequence

Each slice ends with a demonstration through a supported caller, a focused check and affected regressions.
The check IDs below describe proposed behavior, not existing commands.
Likely locations are `src/gpu_accelerated_face_detection/`, `tests/` and a private evaluation store outside the checkout.
The maintainer can change decomposition while preserving the boundaries.
No new test runner exists today.

### SLICE-001 · Prove one eligible local path

**Trace** — REQ-001 and REQ-008, AC-001 and AC-008, QA-001 and QA-008, DEC-001 and DEC-008.
**After** exact baseline acceptance and authority for the scoped trial.

Qualify the current Windows environment and first eligible detector and encoder.
Through the installed entry point, read authorized fixtures, report upright boxes and anonymous similarities, and display a local result.
Check library loading, provider placement, output shapes, provenance and offline behavior.
Record CPU reference and GPU results separately.
A device listing, successful import or plausible box alone is insufficient.

**CHECK-001.**
A reviewer compares the portrait, repeated depiction, group, distant face and negative scene against pre-labelled examples.
Exercise the wrong digest, unsupported host input and missing GPU provider through the same caller.
Distinguish a model miss from an invalid input or runtime failure.
A CPU-only result can validate the reference reader but cannot unlock GPU claims.
If the current GPU path fails, compare supported process isolation and native bindings before changing Python.
Retain the smallest reproducible failure and release temporary models and working data under the trial's retention rules.

### SLICE-002 · Make the reference album scoreable

**Trace** — REQ-002 and REQ-009, AC-002 and AC-009, QA-002 and QA-009, DEC-009.
**After** SLICE-001 for real scoring.
Synthetic oracle work can proceed independently.

Build a local evaluation path with frozen annotations, eligibility records and a report that accounts for every selected original.
Make the detector-only baseline useful before identity labels are complete.
Keep the final evaluation split sealed.

**CHECK-002.**
Hand-compute a tiny example with a duplicate box, miss, incorrect merge, split, unknown guest and abstention.
Compare every numerator and denominator with the report.
Reject an overlapping burst, missing result or changed manifest.
Rerun CHECK-001.
A broken split invalidates dependent scores, never the source labels.
Retain the prior intact evaluation revision.

### SLICE-003 · Import a folder and resume it

**Trace** — REQ-001 and REQ-007, AC-001 and AC-007, QA-001 and QA-007, DEC-001 and DEC-007.
**After** SLICE-001.
Independent of metric implementation once the source identity contract is settled.

Deliver a resumable local inventory with the reference detector, an overlay reader and explicit no-face and unsupported results.
Demonstrate two paths for one original and an unchanged second import without repeated inference.

**CHECK-003.**
Use real files, all eight orientation markers, HEIF transforms, invalid HDR, path replacement and interruption before and after checkpoint commit.
Compare a resumed inventory and displayed boxes with a clean run.
Run CHECK-001 again.
Discard only the failed staging generation, preserving the previous view.

### SLICE-004 · Recover missed faces in a real album view

**Trace** — REQ-002, AC-002, QA-002, DEC-002.
**After** SLICE-002 and SLICE-003.

Expose global, tiled and eligible fused candidates side by side for the same selected album.
Record pass provenance and verify that a high-resolution source reaches native tiles.
Evaluate a single eligible detector even if the second remains blocked.

**CHECK-004.**
Inspect independently labelled close-ups, small distant faces, overlapping people, flipped landmarks and border windows.
Compare matched-precision recall and duplicate errors against the reference.
Repeat CHECK-002 and geometry cases from CHECK-003.
Withhold a regressing candidate and keep its failure examples private.
Restore the previous detector profile by generation.

### SLICE-005 · Retrieve similar faces from an example

**Trace** — REQ-003, AC-003, QA-003, DEC-003.
**After** SLICE-002 and SLICE-003.
Use a fixed detection set until SLICE-004 qualifies.

Deliver example-based retrieval with an exhaustive small-gallery reference.
Compare single encoders, flip augmentation, landmark refinement, quality routing and any eligible fusion.
Display unassigned results and reasons without creating people.

**CHECK-005.**
Use independent upstream transforms and vectors, known positive and negative pairs and the cosine fusion identity.
Check wrong channel order, altered landmarks, zero vector, wrong dimension and incompatible policy.
Compare per-stratum recognition and abstentions.
Replay CHECK-002 and crop checks.
Withdraw only the rejected embedding space and retain usable earlier evidence.

### SLICE-006 · Search a full snapshot on the GPU

**Trace** — REQ-004, AC-004, QA-004, DEC-004.
**After** SLICE-005.

Replace the small-gallery reference on the active path with blocked exact search.
Keep the CPU comparator for independent checks.
Demonstrate equivalent results under different block sizes and an index rebuild after a generation change.

**CHECK-006.**
Compare every result on a small exhaustive matrix and sampled full-gallery queries.
Include identical scores, a tie spanning blocks, self hits, near-threshold values, prototype duplicates, stale rows and injected resource pressure.
Observe actual GPU execution and completed comparisons.
Run CHECK-005.
If parity fails, disable the candidate index and retain the reference route with its explicit runtime label.

### SLICE-007 · Discover anonymous groups without false bridges

**Trace** — REQ-005, AC-005, QA-005, DEC-005.
**After** SLICE-004 and SLICE-006 with a compatible detection and embedding generation.

Deliver both incremental search and repeatable background reconciliation.
Start in suggestion mode.
Show why a face joined, remained separate or requires review.
Demonstrate search for a singleton and selection of a clear representative.

**CHECK-007.**
Enumerate small graphs with contradictory links, an A–B–C chain, duplicate reflections with a bystander, a phone display, related-looking people, weak leaves and sparse examples.
Use explicit expected memberships and compare shuffled incremental runs after reconciliation.
Test that a weak face never updates a prototype.
Inject a wrong attachment into an otherwise correct group and verify that the release check fails even with zero explicit merges.
Recheck CHECK-004 and CHECK-006.
Reject a conflicting candidate as a unit and leave the prior groups visible.

### SLICE-008 · Correct a result and keep the correction

**Trace** — REQ-006 and REQ-005, AC-006 and AC-005, QA-006 and QA-005, DEC-006 and DEC-005.
**After** SLICE-007.

Complete the keyboard-accessible review journey from a pending ambiguity through confirmation, separation, merge, split, defer, undo and restart.
Changes take effect through the same decision service as automatic assignment.
Rebuild only affected results where correctness can be demonstrated.

**CHECK-008.**
Confirm a reflection, reject an incorrect proposal and split an accidental merge.
Submit a stale edit from another reader, replay a request and interrupt a rebuild.
Compare with a fresh reconstruction from the decision log and rerun CHECK-007.
A conflicted action leaves the earlier state intact and explains what the owner must resolve.
No automated correction may erase an owner decision.

### SLICE-009 · Upgrade, forget and restore a private library

**Trace** — REQ-007, REQ-006 and REQ-008, AC-007, AC-006 and AC-008, QA-007, QA-006 and QA-008, DEC-007 and DEC-008.
**After** SLICE-008.

Demonstrate side-by-side re-embedding, schema compatibility checks, removal of an occurrence, explicit forgetting and restore to a new location.
Include a changed detector that splits one old observation into two candidates.
Review uncertain mappings.

**CHECK-009.**
Kill a disposable run before and after each meaningful publication boundary, simulate insufficient disk and restore a pre-removal backup.
Compare active counts, exclusions, corrections, forgotten items, source digests and reader behavior.
Read a successful export with an independent JSON reader and verify the exact allowed fields, current boxes and absence of identifying payloads.
Refuse a redirected destination and an export racing a removal.
Repeat restore with missing, gapped and stale journal evidence.
Require zero visible results and no export until reconciled.
Verify stale vectors cannot reappear through a warm cache or export.
Repeat CHECK-003, CHECK-006 and CHECK-008.
Refuse migration if restoration is unproven.

### SLICE-010 · Qualify the installed package for personal use

**Trace** — all requirements and criteria, especially REQ-008 and REQ-009, AC-008 and AC-009, QA-008 and QA-009, DEC-008 and DEC-009.
**After** SLICE-009 and every included candidate's qualification.

Build an installable package from locked inputs, inspect its contents and run it outside the checkout on the target machine.
Verify both the library and command-line reader.
Include licence and notice checks, version reporting, an offline setup guide and local recovery instructions.
The user must be able to tell which model ran, which originals were skipped and which suggestions need review.

**CHECK-010.**
Run the full affected suite, the untouched evaluation and the installed offline canary.
Compare measured accuracy, load times, resource peaks and review burden against the frozen reference.
Test a missing model, altered package manifest and absent GPU.
Verify public artifacts contain only intended project materials.
Keep review-only operation if promotion is unsupported.
Revert to the verified previous package and compatible generation if the canary fails.

## Verification and release handoff

The maintainer owns the sequence.
After the first working path, evaluation and durable import may progress separately against one agreed sample contract.
Detector and encoder trials may then use the same frozen inputs independently.
Serialize changes to shared geometry, scoring semantics and generation publication.
Re-evaluate the combined winner through the real reader.
An improvement on fixed crops alone cannot prove an end-to-end gain.

**Test boundaries.**
Place regressions in the suites that own admission, geometry, inference, evaluation, grouping, review and recovery.
Public tests use generated geometry, hand-constructed vectors and appropriately licensed fixtures only.
Mock external failures such as unavailable devices and disk exhaustion where necessary.
Use real SQLite files, file handles, decoders, trained artifacts and the target GPU for claims about those boundaries.
A mock cannot establish GPU placement, image quality, face accuracy or restore success.

**Proposed verification commands.**
There is no executable project yet.
Once the package, locked environment and tests exist, the intended local entry point is `uv run --frozen python -m pytest` with focused selections mapped to the check IDs.
Verify the actual runner and selection before reporting results.
A separate installed-wheel exercise must exclude source-tree imports.
Keep the private evaluation harness offline and outside public CI.
Each result records the candidate and reference revisions, effective inputs and exclusions, dependency and model digests, driver, runtime, precision, hardware, evidence location, outcome and remaining uncertainty in the private task record.

**Independent assurance.**
Before activation, a verifier other than the implementer independently recomputes selected metrics, checks the held-out split, challenges prohibited merges and reviews recovery evidence.
A privacy reviewer traces a rejected input and a successful run through logs, storage, exports, packaging and deletion.
A numerical reviewer checks provider placement, tie behavior and precision.
These reviews may use synthetic reproductions and aggregate evidence.
Do not send private samples to a reviewer or service without separate authority.
Preserve the defect, correction and affected rerun when a check fails.

### Rollout and observation

1. **Disposable trial.**
   The maintainer verifies the installed package on approved fixtures in an isolated store.
   Retain the report, inventory and reproducible failures.
   Remove only owned, dispensable derivatives after the trial.
2. **Private canary.**
   With authorization, the owner selects a small representative album.
   Run offline in suggestion mode.
   Compare overlays and proposed groups with manual review, including a mirror, a difficult crowd and a genuine no-face scene.
   Stop for unexpected external communication, changed originals, constraint violations, missing decisions, unexplained coverage loss or unreconciled counts.
3. **Controlled expansion.**
   After a successful restore exercise and review of the frozen evaluation, expand by resumable imports.
   Show completed, refused, failed and pending counts, peak resource use and ambiguous groups.
   Enable only the operations supported by evidence.
   Pause between batches without losing decisions.
   The first release may remain review-only.
4. **Steady use.**
   The owner inspects the first full reconciliation and changes in correction rate, review backlog, unknown identities and missed-face reports after each profile update.
   Keep observability local.
   A spike is a reason to compare with the previous generation, not a basis for automatically relaxing thresholds.

On a hard failure stop affected publication, preserve the last valid view and isolate the failing artifact.
If disclosure is suspected, disable further processing and assess the exposure with the owner.
For database or compatibility failure follow DEC-007.
Remove superseded caches and failed staging once references, corrections and recovery evidence are reconciled.
The maintainer reports what was observed and what remains unavailable before restart.

### Replanning triggers and owner decisions

| Uncertainty                                                     | Cheapest deciding observation                                                                                            | Consequence and independent work                                                                                                                                          |
| --------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Preferred weights may exclude ordinary personal use.            | Check the exact file grant and obtain written clarification if ambiguous.                                                | Exclude unresolved artifacts. Continue with eligible comparators. Ask the owner only if a paid or differently scoped option becomes necessary.                            |
| A shared Windows runtime may be impossible.                     | Load a pinned minimal graph in an isolated current interpreter and inspect provider execution through the actual reader. | Prefer current supported bindings. Present an exception with measured consequences if isolation requires an older interpreter. Annotation and geometry work can continue. |
| Reflection evidence may be unreliable.                          | Inspect false exclusions on a labelled mixed frame and a matched ordinary group.                                         | Route ambiguous pairs to review. Preserve confirmed separations. Continue detection and retrieval.                                                                        |
| Added models may improve recall while contaminating identities. | Compare paired candidate and reference errors at matched coverage on the frozen split.                                   | Retain the eligible reference or suggestion mode. Bring a concrete trade-off to the owner before changing automatic behavior.                                             |
| Dense groups or upgrades may exceed available resources.        | Measure the largest component, temporary storage and a copy-and-restore rehearsal.                                       | Reduce working-set occupancy or pause. Replan storage before adopting external vectors. Continue using the prior generation.                                              |

No further design preference is needed to describe the first trial.
The actual next implementation decision is the owner's acceptance of an exact baseline and authorization of that trial.
If the starting repository, intended use, source contract or eligible artifacts change, reassess the affected decisions and proofs before proceeding.
Publication of this plan does not establish a working package, verified model rights, accuracy on private photographs or release readiness.
