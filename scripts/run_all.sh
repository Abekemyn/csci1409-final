#!/usr/bin/env bash
# All training runs. Model choices are made on VALIDATION only; the test set is not used here.
set -euo pipefail
cd "$(dirname "$0")/.."
EPOCHS=${EPOCHS:-20}

python scripts/freeze_test.py --verify          # test set must be unchanged since it was committed

# 1) Main comparison, 3 seeds each: scratch CNN baseline vs fine-tuned ResNet18
for s in 0 1 2; do
  python -m src.train --model scratch  --seed $s --epochs $EPOCHS
  python -m src.train --model finetune --seed $s --epochs $EPOCHS
done

# 2) ResNet18 as a frozen feature extractor (one seed)
python -m src.train --model frozen --seed 0 --epochs $EPOCHS

# 3) Regularization test: data augmentation on vs off (one seed each)
python -m src.train --model finetune --seed 0 --epochs $EPOCHS --no-aug
python -m src.train --model scratch  --seed 0 --epochs $EPOCHS --no-aug

# Validation predictions + summary (allowed to look at as often as needed)
for r in runs/*/; do python -m src.evaluate --run "$r" --split val; done
python -m src.summarize --split val
