# Slides (max 5, ~2 minutes)

1. **Task & question** — 6 tenge denominations; pretrained vs scratch on real phone photos. One photo per class.
2. **Data** — sources, counts per split, group split by physical banknote, test set frozen (commit hash + date).
3. **Models** — scratch CNN vs ResNet18 (fine-tuned / frozen), loss, optimizer, augmentation.
4. **Results** — table macro-F1 mean ± std (3 seeds), loss curves, confusion matrix.
5. **Errors & negative result** — error causes with counts + 3 example photos; what did not work and why.
