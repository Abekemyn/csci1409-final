# Does transfer learning work on real phone photos of tenge banknotes?

CSCI1409 Final Project — **Option A**.
Task: classify a photo of a Kazakhstani banknote into one of **6 classes**:
`500`, `1000`, `2000`, `5000`, `10000`, `20000` tenge.

**Main comparison:** ImageNet-pretrained ResNet18, fine-tuned, against a small CNN trained from scratch.
**Main metric:** macro-F1 on my own test set of phone photos (3 seeds, mean ± std).

| | |
|---|---|
| Test set | own phone photos, `data/test/` (≥150, frozen before training, see `data/test/TEST_MANIFEST.csv`) |
| Train/val data | `data/train_pool/`: web images (`web_*`, sources in `web_sources.csv`) + own training photos (`<class>_o*`) |
| Code | `src/` (training, evaluation, metrics), `scripts/` (data preparation, run lists) |
| Experiment log | `experiments.csv` (every run, failed ones too) |
| Results | `results/`, per run in `runs/<run_id>/` |
| Weights | GitHub Release `v1.0` (link below) |
| Demo | `demo.ipynb` — one cell |

## Results

Test set: **152 own phone photos** (`data/test/`, frozen and pushed in commit `96db6c2` before any training).
Per class: 500 — 28, 1000 — 27, 2000 — 20, 5000 — 27, 10000 — 40, 20000 — 10.
Three phones: Samsung Galaxy A26 (`t01`), iPhone 13 Pro Max (`t02`), iPhone 15 Pro Max (`t03`).

**3 seeds, mean ± std (sample std over seeds 0, 1, 2):**

| Model | Epochs | Val macro-F1 | **Test macro-F1** | Test accuracy |
|---|---|---|---|---|
| Small CNN from scratch | 8 | 0.896 ± 0.008 | **0.650 ± 0.013** | 0.678 ± 0.034 |
| ResNet18 fine-tuned (ImageNet) | 8 | 0.987 ± 0.004 | **0.626 ± 0.021** | 0.632 ± 0.024 |

Per seed (test macro-F1): scratch 0.648 / 0.639 / 0.664, ResNet18 0.643 / 0.602 / 0.633.
Summary files: `results/test_summary.csv`, `results/test_per_run.csv`.

Recompute: `python -m src.metrics runs/<run>/test_predictions.csv` (copies in `results/test/`).

**Main finding: a large drop from validation to own photos, and no gain from pretraining on them.**
* Validation (Mendeley + web, same distribution as training) is almost perfect for ResNet18 (0.99),
  but on own phone photos both models fall to ~0.65 macro-F1. This is distribution shift:
  different backgrounds, light, hands, and new banknote series.
* The biggest error is **1000 → 5000** (ResNet18: 21 of 27). The new 2024-series 1000 note is
  pink-orange like 5000 and is rare in the training data; the model relies on colour, not on the number.
* ResNet18 also predicts **10000 → 5000** on 16 of 40 photos of the old blue 10000 series.
* On the test set the scratch CNN is even slightly ahead (0.650 vs 0.626 macro-F1, about 1–2 std,
  152 photos, one photo ≈ 0.7 % accuracy), so pretraining gave **no gain on own photos**. This is a **negative result**: pretraining helped a lot on
  validation (+10 points) but not on real photos, because the training data does not cover them.
* Limitation: 20000 has only 10 test photos, all from one phone session.

Confusion matrices for seed 0 (rows = true, columns = predicted; order 500, 1000, 2000, 5000, 10000, 20000):

```
ResNet18 fine-tuned            Small CNN from scratch
[[25  0  0  0  3  0]           [[17  0  0  7  4  0]
 [ 0  5  0 21  0  1]            [ 0  7  0 19  0  1]
 [ 1  0  9  4  1  5]            [ 2  0 16  0  0  2]
 [ 0  0  0 27  0  0]            [ 0  0  0 27  0  0]
 [ 0  0  0 16 23  1]            [ 1  0  1  9 27  2]
 [ 0  0  0  0  0 10]]           [ 0  1  0  2  1  6]]
```

Earlier pilot (150 Mendeley images held out, before the own photos existed): ResNet18 0.993, small CNN
0.845 macro-F1 — files in `results/pilot/`. The pilot was far too optimistic compared with own photos.

Weights: `https://github.com/Abekemyn/csci1409-final/releases/tag/v1.0`

## Data

### Sources
* **Web images (training/validation only).** Wikimedia Commons and Openverse via their public APIs
  (`scripts/download_web.py`). Every file is listed in `data/train_pool/web_sources.csv` with page URL,
  license and author. Images were checked by hand; wrong ones were deleted (see rules below).
* **Kazakh Banknote Image Dataset** (training/validation only): Mendeley Data, CC BY 4.0,
  https://data.mendeley.com/datasets/gyw87k93yb/1 (`scripts/download_mendeley.py`). Real photos of notes on varied
  backgrounds; folders 500, 1000, 2000, 5000_new, 5000_new_single, 5000_old, 10000, 20000 are used, the `Mix` folder
  (several denominations in one photo) is not. Many photos show several notes **of the same denomination**; the label
  is that denomination. Files listed in `data/train_pool/mendeley_sources.csv` with the original SHA-256.
* **Own training photos.** Taken with my phone, banknotes with ids `o01, o02, …`.
* **Own test photos.** Taken with phones, ids `t01, t02, t03` = one photo session per phone.
  No synthetic or web images in the test set. Originals with EXIF are kept on my laptop and shown at the defense;
  the committed copies are resized to 1024 px and keep their EXIF (date, camera).

No synthetic or generated images are used anywhere.

### File names
`data/<split>/<class>/<class>_<object>_<k>.jpg`, e.g. `data/test/5000/5000_t03_07.jpg` = 7th photo of test banknote t03.
Web images: `web_<site>_<hash>.jpg`. Mendeley images: `mendeley_<folder>_<file>.jpg`.

### Splits and leakage control
1. **Test set** = everything in `data/test/`. Committed and frozen (`scripts/freeze_test.py` writes SHA-256 of
   every file) **before any training**. `scripts/freeze_test.py --verify` runs before every training and evaluation.
2. **Train/val** = `data/train_pool/`, split 80/20 with `StratifiedGroupKFold` (seed 42).
   The group is the physical banknote (`<class>_<object>`) or the single web image, so photos of the same
   banknote are never in both train and val. Known limitation: the Mendeley photos carry no banknote id, so the
   same physical notes can appear in both train and val there; validation scores can be optimistic. This is one
   reason the final answer comes only from my own test set of different banknotes.
3. A banknote id is never used in both train_pool and test (`make_splits.py` stops with an error otherwise).
4. Near-duplicates are found with a perceptual hash (`scripts/check_duplicates.py`, Hamming distance ≤ 6).
   Duplicates inside train_pool are removed; any train_pool ↔ test match stops the pipeline.
5. All choices (epochs, learning rate, augmentation, best epoch) are made on **validation macro-F1**.
   The test set is evaluated once, at the end (`scripts/final_test.sh`), logged in `results/test_evaluations.csv`.

### Labeling rules
* The label is the **denomination printed on the note**, regardless of series (old 2006–2012 design or the new
  "Saka style" 2023+ design), side (front or back) or orientation.
* One test photo shows **one banknote** (training photos may show several notes of the same denomination). The note must cover at least ~30% of the frame and the denomination must be
  readable for a human.
* Allowed: partial folding, hand holding the note, any background, any light, angles up to ~45°.
* **Unclear cases:**
  * Two or more different notes in one photo → not used (deleted).
  * Note covered by more than half, or denomination not readable → not used.
  * Commemorative / souvenir notes, coins, drawings, scans of a whole sheet, collages of several notes → not used.
  * Web image of a specimen ("ОБРАЗЕЦ"/"SPECIMEN" overprint) → kept, label = its denomination.
  * Old 200-tenge notes and other currencies → not used (not in our classes).
* Examples:

| File | Label | Why |
|---|---|---|
| `data/test/1000/1000_t01_01.jpg` | 1000 | front side, table, daylight |
| `data/test/1000/1000_t01_05.jpg` | 1000 | back side, held in hand, 30° angle |
| `data/test/5000/5000_t02_03.jpg` | 5000 | partly folded, number still readable |
| (deleted) | — | 2000 and 5000 notes on one photo |

* Privacy: banknotes contain no personal data; photos with faces, cards, documents or screens were removed or cropped.

## Models

| | Small CNN (baseline) | ResNet18 fine-tuned | ResNet18 frozen |
|---|---|---|---|
| Init | random | ImageNet | ImageNet |
| Trainable | all (~0.39 M) | all (~11.2 M) | last layer only (~3 k) |
| Structure | 4 × [conv3×3 → BN → ReLU → maxpool] (32-64-128-256) → global avg pool → dropout 0.3 → linear | ResNet18, new `fc` 512 → 6 | same, backbone frozen |
| LR | 1e-3 | 1e-4 | 1e-3 |

Common: input 224×224, ImageNet normalisation, **cross-entropy loss**, **AdamW** (weight decay 1e-4),
cosine learning-rate schedule, batch 32, 8 epochs (reduced from 20 for time), best epoch chosen by validation macro-F1.

Augmentation (train only): random resized crop (scale 0.6–1), rotation ±15°, perspective, colour jitter.
No horizontal flip: a mirrored banknote does not exist in reality.

Why macro-F1: every denomination counts equally even if the classes are not perfectly balanced; accuracy alone
can hide one class that is always wrong.

## Reproduce

```bash
pip install -r requirements.txt
python scripts/freeze_test.py --verify     # test set unchanged
python scripts/check_duplicates.py         # no leakage
python scripts/make_splits.py              # data/splits/*.csv
bash scripts/run_all.sh                    # all training runs + validation results
bash scripts/final_test.sh                 # once: test predictions, summary, error lists
```
Single run: `python -m src.train --model finetune --seed 0` (see `experiments.csv` → `command` for every run).
Recompute a reported number **from the saved predictions, without the model**:
```bash
python -m src.metrics runs/finetune_aug_d0.0_s0/test_predictions.csv
```
Inference on a new photo: `python -m src.predict --weights finetune_aug_d0.0_s0.pt photo.jpg` or `demo.ipynb`.

Hardware, library versions and seed of each run: `runs/<run_id>/env.json`, `runs/<run_id>/config.json`.
Training was done on a MacBook (Apple MPS), about 70 s per epoch.

## Error analysis
`python -m src.errors --run runs/<run>` lists every test error (`results/errors/<run>/errors.csv`) and draws
`errors_grid.png`. Each error was then labelled by hand with a cause: `light`, `angle`, `background`,
`look-alike`, `label-error`, `other`; counts via `--count`.

## AI-use statement
I used Claude (Anthropic) as an auxiliary tool to explain questions, help write and debug code, and review my
writing. I checked, ran and can explain every line in this repository.
