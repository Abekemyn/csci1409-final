# Report template (1–2 pages → export to PDF)

**Title:** Does transfer learning work on real phone photos of tenge banknotes?
**Author:** … · CSCI1409 Final Project, Option A · repo: https://github.com/baimukhanalan/csci1409-final

## 1. What I did
Six-class classifier for Kazakhstani banknotes (500…20 000 ₸). Trained on N web images + M own photos,
tested on T own phone photos of *different physical banknotes* (frozen in git before training, commit `…`).
Question: how much better is a fine-tuned ImageNet ResNet18 than a small CNN trained from scratch?

## 2. Data and splits
Table from `data/splits/split_counts.csv`. Group split by physical banknote (StratifiedGroupKFold, seed 42),
pHash duplicate check (distance ≤ 6), no banknote id shared between train_pool and test.

## 3. Models and loss
* Baseline: 4 conv blocks (32-64-128-256) + GAP + dropout 0.3 + linear, ~0.39 M params, LR 1e-3.
* ResNet18 ImageNet, new fc 512→6, all layers trained, LR 1e-4. Frozen variant: only fc (3 078 params).
* Loss: cross-entropy. Optimizer AdamW (wd 1e-4), cosine schedule, 20 epochs, batch 32,
  best epoch by validation macro-F1.

## 4. Experiments (test set, evaluated once)
| Run | Seeds | macro-F1 | accuracy |
|---|---|---|---|
| Scratch CNN + aug | 3 | x.xx ± x.xx | |
| ResNet18 fine-tuned + aug | 3 | x.xx ± x.xx | |
| ResNet18 frozen + aug | 1 | | |
| ResNet18 fine-tuned, no aug | 1 | | |
| Scratch CNN, no aug | 1 | | |
Loss curves: `runs/*_s0/curves.png`. Confusion matrix of the best model.

## 5. Error analysis
≥10 errors of the main model grouped by cause (light / angle / background / look-alike / label error) with counts,
2–3 example images. Which pairs of denominations are confused and why (colour, layout, old vs new series).

## 6. Negative result
One thing that did not work and why (e.g. frozen extractor much weaker than fine-tuning because ImageNet features
do not separate banknote designs; or augmentation did not help the pretrained model).

## 7. System design
Phone app for visually impaired users / cash-counting kiosk: camera frame → resize 224 → ResNet18 (ONNX/TFLite,
~45 MB, <50 ms on phone) → if max probability < threshold (chosen on val) ask to retake the photo.
Monitoring: log low-confidence frames; new banknote series → collect photos, relabel, fine-tune, re-test on a
fresh frozen test set before release.

## 8. AI-use statement
I used Claude (Anthropic) as an auxiliary tool to explain questions, write and debug code and review my writing.
