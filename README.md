# WhaleShark-Detection-Algorithm

**Objective:** Train and evaluate a lightweight CNN (transfer learning) to detect whale sharks in aerial/drone imagery. 
Includes a synthetic pattern generator to simulate "spot" patterns so the pipeline runs fully offline.

**Why it matters:** Passive monitoring supports conservation—automated detection cuts manual annotation time and expands survey coverage.

## Features
- **Data pipeline:** synthetic dataset builder (positive = dotted "spot" patterns, negative = blank/other); plug in real images by replacing `data/`.
- **Model:** ResNet18 transfer learning for binary classification (shark vs. not-shark).
- **Training loop:** early stopping on validation AUROC.
- **Inference script:** produces per-image probabilities and grad-CAM-like saliency (approx) via guided backprop substitute.
- **Metrics:** Accuracy, Precision, Recall, AUROC; inference latency per image.

## Quickstart
```bash
pip install -r requirements.txt
python scripts/build_synth_dataset.py --n 400 --img 128
python scripts/train_model.py --epochs 3 --batch 16
python scripts/infer.py --images data/val
```

Artifacts:
- `artifacts/metrics.json`, `artifacts/learning_curve.png`
- `artifacts/example_inference.png` (grid of sample predictions)
