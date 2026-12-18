#!/usr/bin/env bash
# Run ONCE, after all choices are fixed: every trained model on the test set.
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/freeze_test.py --verify
for r in runs/*/; do python -m src.evaluate --run "$r" --split test; done
python -m src.summarize --split test
python -m src.errors --run runs/finetune_aug_d0.0_s0
python -m src.errors --run runs/scratch_aug_d0.3_s0
