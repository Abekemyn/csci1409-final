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

> **Status at submission: the required test set of own phone photos was NOT collected.**
> The numbers below are a **pilot** only: 150 public Mendeley images (25 per class) held out
> from training (`scripts/make_pilot_split.py`, list in `results/pilot/pilot_test_list.csv`).
> They are not own photos, one seed only, and the Mendeley set may contain several shots of the
> same physical banknote, so these scores are likely optimistic. The final 3-seed evaluation on
> own photos (`scripts/final_test.sh`) has not been run.

**Pilot (Mendeley hold-out, n=150, seed 0):**

| Model | Pilot accuracy | Pilot macro-F1 | Best val macro-F1 |
|---|---|---|---|
| Small CNN from scratch | 0.847 (127/150) | 0.845 | see `results/pilot/` |
| ResNet18 fine-tuned (ImageNet) | 0.993 (149/150) | 0.993 | 0.984 |

Pretraining gave about +15 macro-F1 points in the pilot. The scratch CNN was weakest on 500 and
20000 (recall 0.64) and over-predicted 10000 (precision 0.65). Predictions are saved in
`results/pilot/*_pilot_test_predictions.csv`; metrics can be recomputed with
`python -m src.metrics results/pilot/<file>.csv`.

**Sanity check on one own photo** (`examples/own_photo_1000_2024.png`, new 2024-series 1000 tenge,
held in hand; sent as a screenshot, so no EXIF). This is one photo, not the test set.

| Model | Top prediction | Confidence | Runner-up |
|---|---|---|---|
| ResNet18 fine-tuned | **1000** (correct) | 0.57 | 5000 (0.31) |
| Small CNN from scratch | **1000** (correct) | 0.85 | 5000 (0.13) |

Both are right, but the fine-tuned model is unsure. The 2024 series has a new design that is
likely missing from the Mendeley training data, which is exactly the kind of distribution shift
the own-photo test set is meant to measure.

**Planned final table (own phone photos, not filled):**

| Model | Seeds | Test macro-F1 (mean ± std) | Test accuracy |
|---|---|---|---|
| Small CNN from scratch (baseline) | 3 | | |
| ResNet18 fine-tuned | 3 | | |
| ResNet18 frozen feature extractor | 1 | | |
| ResNet18 fine-tuned, no augmentation | 1 | | |
| Small CNN, no augmentation | 1 | | |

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
* **Own test photos.** Taken with my phone, *different physical banknotes* with ids `t01, t02, …`.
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
cosine learning-rate schedule, batch 32, 20 epochs, best epoch chosen by validation macro-F1.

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
Training was done on a free Google Colab T4 GPU (`notebooks/colab_train.ipynb`).

## Error analysis
`python -m src.errors --run runs/<run>` lists every test error (`results/errors/<run>/errors.csv`) and draws
`errors_grid.png`. Each error was then labelled by hand with a cause: `light`, `angle`, `background`,
`look-alike`, `label-error`, `other`; counts via `--count`.

## AI-use statement
I used Claude (Anthropic) as an auxiliary tool to explain questions, help write and debug code, and review my
writing. I checked, ran and can explain every line in this repository.
