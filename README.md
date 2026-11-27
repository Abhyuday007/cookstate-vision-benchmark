# CookState Benchmark

A reproducible benchmark of vision foundation models for cooking-state recognition,
with an unseen-food generalization study and CPU edge-deployment measurements.

> Status: implementation complete and verified on the official 141-image USF public sample.
> Full-dataset S1/S2 results remain blocked because the public Box links contain sample
> archives rather than the 9,309-image v2 dataset. Every number below is traceable to JSON
> in `results/` and explicitly labelled as a sample result.

## Deadline-ready cooking-stage detector

While full USF access is pending, the repository also contains a completed YOLOv8n
object-detection experiment on the public **Patty Cooking Stage Identifier** dataset
(CC BY 4.0). It uses 287 images and 2,629 labelled boxes across cooked patty, cooked patty
with cheese, raw patty, and seasoning classes. On its supplied 26-image test split, the
model reached 0.517 mAP@50 and 0.354 mAP@50--95, with 0.889 precision and 0.447 recall.
It was exported to an 11.5 MB ONNX model and measured at 81.4 ms/image CPU inference
inside the evaluation pipeline.

Run `python3 scripts/train_patty_yolo.py` to reproduce the training, held-out evaluation,
and ONNX export. The experiment is a credible prototype, not a general kitchen benchmark:
the dataset is highly class-imbalanced and contains nearby video frames, so its random
frame split may overestimate performance on unseen kitchens or videos.

## Questions this project answers

1. How does end-to-end ImageNet ResNet-50 fine-tuning compare with frozen DINOv2 and
   CLIP representations under the same data and tuning budget?
2. How much performance falls when all examples of selected food objects are held out?
3. What model-size, fidelity, and CPU-latency trade-offs follow from static INT8 ONNX
   quantization?

The dataset contains still images collected from web search. This benchmark does not model
time, cooking progression, detection, segmentation, or a real robot.

## Integrity status

| Requirement | Status |
|---|---|
| Repository, configs, tests, and command workflow | Implemented |
| Official public sample download and integrity hash | Complete |
| Full-data access and object labels | Blocked on response from USF maintainer |
| Sample S1 duplicate-aware split | Complete: 99/20/22 train/val/test |
| DINOv2, CLIP, and ResNet multi-seed metrics | Complete on public sample |
| 100-image single-annotator error audit | Pending model errors and owner review |
| Best-model ONNX, static/dynamic INT8, equivalence, and latency | Complete on public sample |
| YOLOv8 cooking-stage detector and ONNX export | Complete on public patty dataset |
| Two-minute demo recording | Pending measured outputs |

## Dataset access

The official [USF RPAL dataset page](https://rpal.cse.usf.edu/datasets_cooking_state_recognition.html)
states that the full dataset is provided by its maintainer after a request describing the
intended use. It lists version 2.0 as 9,309 images, 18 object types, and 11 cooking states,
with object labels for 7,629 images. These counts must be rechecked against received files.

Do not commit images. After access is approved, follow `data/raw/README.md` to place the
files and metadata locally.

## Verified public-sample result

The official `sample_dataset2.0.zip` contains 141 images across 11 state classes, but no
food-object labels. On the frozen duplicate-aware split (test N=22), the frozen DINOv2
ViT-S/14 probe reached 59.1% accuracy and 0.579 macro-F1; CLIP reached 59.1% accuracy and
0.542 macro-F1. The ResNet-18 sample run reached 0.112 +/- 0.045 macro-F1 across three
seeds. These values are diagnostic only: the test confidence intervals are wide and S2 is
impossible without object labels.

The validation-selected DINOv2 pipeline exported to ONNX with a maximum absolute PyTorch
logit difference of 9.66e-6. Dynamic INT8 reduced model size from 86.7 MB to 22.5 MB and
single-thread median latency from 243.7 ms to 109.6 ms/image (2.22x), with 95.5% top-1
agreement on the 22-image test subset. Static INT8 was faster but materially reduced
macro-F1, so dynamic INT8 is the recommended sample deployment artifact.

## Reproduction

Python 3.10+ is required. A CUDA GPU is recommended for model training.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -e '.[dev]'
make data
make features
make train
make eval
```

`make data` validates every file, logs corrupt images, computes SHA-256 and 64-bit pHash,
groups near-duplicates, and creates both frozen splits. `make features` caches DINOv2 and
CLIP embeddings. `make train` runs the majority baseline, ResNet-50 fine-tuning, and both
linear probes for seeds 0, 1, and 2. `make eval` writes `results/summary.json`.

`make export` selects the representation with the highest mean S1 validation macro-F1,
exports the best seed from that representation, and uses training images only for INT8
calibration. `make bench` measures the selected FP32 and INT8 graphs. Selection never reads
test performance.

The final run must use 256 fixed images for PyTorch/ONNX equivalence, 200 training images
for INT8 calibration, and batch-one timing with 20 warm-ups, 200 runs, and three repeats.

## Data and split rules

- S1: state-stratified, duplicate-group-aware 70/15/15 train/validation/test split, seed 42.
- S2: at least three food objects and at least 15% of labelled images are held out by a
  deterministic frequency-stratified rule. Unlabelled objects are excluded from S2.
- Images or duplicate groups never cross split boundaries.
- Test sets are evaluated only after hyperparameters are selected on validation data.

## Models and measurement

| ID | Representation | Regime |
|---|---|---|
| E0 | Majority class | Baseline |
| E1 | ImageNet ResNet-50 | Full fine-tune, class-weighted cross-entropy |
| E2 | DINOv2 ViT-S/14 | Frozen features, class-weighted logistic regression |
| E3 | CLIP ViT-B/32 | Frozen features, class-weighted logistic regression |

Every trained model reports accuracy, macro-F1, weighted-F1, per-class metrics, normalized
confusion matrix, and a 1,000-resample macro-F1 confidence interval. Differences smaller
than seed variation or confidence intervals are not interpreted as wins.

## Tests

```bash
make test
make lint
```

Tests cover label round-trips, metric behavior, split disjointness, unseen-object isolation,
pHash distance, and ONNX input shape validation. The ONNX test is skipped only when the
optional runtime is not installed.

## Limitations

- Still images provide no temporal signal or monotonic state progression.
- Web-sourced images can contain label ambiguity, near-duplicates, and domain bias.
- The unseen-object result depends on a small, fixed set of held-out foods.
- The label-noise audit is performed by one annotator.
- Deployment measurements cover ONNX Runtime on one CPU, not a phone or robot.

## AI assistance disclosure

An AI coding assistant helped translate the approved PRD into repository boilerplate,
tests, plotting/metric utilities, and documentation. The owner must review and understand
every split, metric, training, export, and quantization function before publishing results.
All measurements and manual audit decisions remain the owner's responsibility.

## References

- He et al., “Deep Residual Learning for Image Recognition,” CVPR 2016.
- Oquab et al., “DINOv2: Learning Robust Visual Features without Supervision,” 2023.
- Radford et al., “Learning Transferable Visual Models From Natural Language Supervision,” 2021.
- USF Robot Perception and Action Lab, Cooking State Recognition Challenge Dataset.

Code is MIT licensed. Dataset use and redistribution are governed separately by terms
supplied by the dataset maintainer.

