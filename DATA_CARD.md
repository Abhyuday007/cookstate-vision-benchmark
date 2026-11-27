# Data card

## Dataset

- Name: USF Cooking State Recognition Challenge, version 2.0
- Maintainer: Robot Perception and Action Lab, University of South Florida
- Official page: <https://rpal.cse.usf.edu/datasets_cooking_state_recognition.html>
- Intended use: research benchmark for fine-grained cooking-state recognition
- Public-sample access date: 2026-11-27
- Public archive: `sample_dataset2.0.zip`, 16,402,901 bytes
- Public archive SHA-256: `5d55633844fd29c83b49fd26ef26d3b3c08842d230b6938580ab82355b9d5d1e`
- Full dataset: not publicly exposed by the linked Box files; request pending

The official page reports 9,309 images, 18 object types, and 11 states. It reports 7,629
images with object labels and 1,680 without a clear object label. These values are source
claims, not yet locally verified.

The downloaded official public archive contains 141 readable JPEGs, 11 state classes, and
no food-object labels. Its internal directory name is `sample_dataset1.2`; the official web
page links it under dataset v2.0 as `sample_dataset2.0.zip`. This naming inconsistency is
preserved and documented rather than silently corrected.

## Terms and redistribution

The official page requires contacting the maintainer with a full description of intended
use to receive the full dataset. It does not state a complete license or redistribution
grant. Therefore this repository redistributes no images, and no sample grid will be
published until written terms explicitly permit it. Record the maintainer's response here
before running or releasing the benchmark.

The public sample is used locally for pipeline verification. It is ignored by Git and is
not redistributed by this repository.

## Labels

State order is fixed in `configs/benchmark.yaml`:

`whole, peeled, floured, sliced, diced, grated, julienne, juice, creamy, mixed, other`

Object labels are used only for the unseen-object study. Empty object labels remain eligible
for S1 when the state is valid, and are excluded from S2.

## Validation and exclusions

`make data` opens and decodes every image, converts it to RGB for hashing, and logs missing,
corrupt, or unreadable files to `data/rejected_images.csv`. It records dimensions, SHA-256,
and a 64-bit perceptual hash in the local manifest. Images at pHash Hamming distance 6 or
less are transitively grouped before splitting. Threshold inspection on actual image pairs
is required and any adjustment must be recorded in `reports/decision_log.md`.

## Splits

- S1 standard: duplicate-group-aware, approximately state-stratified 70/15/15 split.
- S2 unseen-object: deterministic frequency-stratified food selection, at least three food
  types and 15% of object-labelled images in test; remaining objects form train/validation.
- Seed: 42.

Committed split CSVs are generated only once data access is resolved. Any later change
invalidates prior metrics and must be logged.

## Known risks

Web-search provenance, ambiguous neighboring states, class imbalance, near-duplicates,
unknown redistribution rights, and missing object labels can all bias results. The manual
audit and per-object/per-state reports are required before interpreting model differences.

