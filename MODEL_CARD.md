# Model card

## Model family

This repository compares an ImageNet-pretrained ResNet-50 fine-tuned end to end, a frozen
DINOv2 ViT-S/14 with a class-weighted logistic-regression head, and a frozen CLIP ViT-B/32
image encoder with the same head. The final deployment model is selected by S1 validation
macro-F1, with smaller serialized size as the tie-breaker.

## Intended use

Research and portfolio evaluation of still-image cooking-state recognition and transfer to
unseen foods. The system is not approved for safety-critical cooking, autonomous robot
control, food-safety decisions, or production use.

## Inputs and outputs

- Input: RGB still image, resized/cropped to 224 x 224 using each backbone's official
  preprocessing.
- Output: one of 11 cooking-state labels.
- No object detector is included; the benchmark assumes the relevant food dominates the
  image.

## Training and evaluation

All representations use the same frozen S1 and S2 CSVs. E1 uses class-weighted
cross-entropy, AdamW, cosine scheduling, and early stopping on validation macro-F1. E2/E3
cache frozen features and select logistic-regression C on validation only. Seeds are 0, 1,
and 2. The test split is used once after selection.

## Results

On the official public sample (N=141; 11 classes; test N=22), DINOv2 reached 59.1%
accuracy and 0.579 macro-F1, CLIP reached 59.1% accuracy and 0.542 macro-F1, and the
fine-tuned ResNet-18 sample run averaged 0.112 +/- 0.045 macro-F1 across three seeds.
These are pipeline-validation measurements, not full-dataset benchmark claims.

The DINOv2 ONNX export passed numerical equivalence at 9.66e-6 maximum absolute logit
difference. Dynamic INT8 produced a 22.5 MB artifact with 95.5% top-1 agreement and
approximately 109.6 ms/image single-thread median latency on this Mac. The 22-image test
set is too small to establish an accuracy difference after quantization.

## Deployment

The winning S1 validation model is exported to dynamic-batch ONNX. Static INT8 calibration
uses 200 training images only. The release must include PyTorch/ONNX maximum logit error,
FP32/INT8 accuracy and macro-F1 delta, top-1 agreement, serialized sizes, and batch-one CPU
latency under the protocol in the PRD.

## Limitations and ethical notes

The labels are web-sourced and may encode annotation and geographic/cuisine biases. Many
states are visually ambiguous, and a single label can suppress valid multi-food content.
Unseen-food results do not establish unseen-kitchen, camera, culture, or temporal transfer.
Do not interpret attention or Grad-CAM visualizations as causal explanations.

