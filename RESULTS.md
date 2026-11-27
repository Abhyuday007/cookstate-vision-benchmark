# Results

## Patty cooking-stage detection

A YOLOv8n detector was trained for 20 epochs at 416 px on the public Patty Cooking Stage
Identifier dataset (210 train, 51 validation, 26 test images; 2,629 boxes; four classes).
The supplied held-out test split produced 0.889 precision, 0.447 recall, 0.517 mAP@50,
and 0.354 mAP@50--95. Evaluation measured 81.4 ms/image CPU inference, and the exported
ONNX graph is 11.5 MB. Full machine-readable results are in
`results/patty_yolo/metrics.json`.

These results must be interpreted cautiously. Only 15 boxes represent cooked patties with
cheese and six represent seasoning, while nearby video frames appear across the dataset.
The supplied random split can therefore overestimate generalization to new videos,
kitchens, cameras, and foods.

These measured results use the official public USF sample, not the full 9,309-image v2
dataset. The sample has 141 images across 11 states and no food-object labels. The frozen
test split contains 22 images (two per class), so confidence intervals are wide and no S2
unseen-food result can be computed.

## Main benchmark

| Model | Split | Accuracy | Macro-F1 mean +/- std | 95% CI | Seen-unseen gap |
|---|---|---:|---:|---:|---:|
| Majority baseline | Sample S1 | 9.1% | 0.015 | n/a | n/a |
| ResNet-18 fine-tune | Sample S1 | 13.6% +/- 4.5% | 0.112 +/- 0.045 | seed JSON | n/a |
| DINOv2 ViT-S probe | Sample S1 | 59.1% | 0.579 | [0.296, 0.674] | n/a |
| CLIP ViT-B/32 probe | Sample S1 | 59.1% | 0.542 | [0.285, 0.648] | n/a |

## Quantization and latency

| Format | Size (MB) | Macro-F1 | FP32 top-1 agreement | Median ms, 1 thread | p95 ms | Median ms, all cores |
|---|---:|---:|---:|---:|---:|---:|
| ONNX FP32 | 86.7 | 0.579 | 100% | 243.7 | 252.6 | 215.3* |
| ONNX static INT8 | 22.4 | 0.394 | 72.7% | 120.9 | 122.0 | 82.1* |
| ONNX dynamic INT8 | 22.5 | 0.618 | 95.5% | 109.6 | 120.8 | 75.2* |

`*` All-core timing was more variable across repeats; see the range in the corresponding
benchmark JSON. Dynamic INT8's apparent F1 increase is one prediction on a 22-image test
set and must not be interpreted as a reliable improvement.

PyTorch-to-ONNX maximum absolute logit difference was 9.66e-6, below the predeclared 1e-3
equivalence threshold. Single-thread latency used batch size 1, 20 warm-up runs, 200 timed
runs, and three full repeats on this Mac.

## Required error analysis

The public sample contains only nine DINOv2 test errors, so it cannot satisfy the required
100-image manual error audit. Object-level slices and the unseen-food study are impossible
because the public sample has no object labels. Both remain blocked on full-dataset access.

The figures in `results/figures/` show model comparison and deployment trade-offs. All
numbers originate in `results/*.json`; no resume or README value should be copied from a
different source.

