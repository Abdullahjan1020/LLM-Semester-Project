# Rumman — Word Unscrambling Contribution Package

This package organizes the existing word-unscrambling dataset and saved experiment outputs.

## Folder contents

- `datasets/unscrambling.json`: five demonstrations and 50 test items.
- `evaluation/unscrambling_evaluation.py`: recalculates accuracy from saved predictions.
- `experiments/unscrambling_analysis.py`: generates accuracy/ablation graphs and prints representative five-shot errors.
- `results/unscrambling_experiment_results.json`: original uploaded prediction records for all four settings.
- `results/unscrambling_results.json`: baseline zero-, one-, and five-shot results.
- `results/ablation_results.json`: revised-prompt ablation result.
- `results/graphs/`: graphs generated from the uploaded results.

## Run from the repository root

```bash
python evaluation/unscrambling_evaluation.py
python experiments/unscrambling_analysis.py
```

The graph script requires `matplotlib` (`pip install matplotlib`).

## Important

The JSON data and predictions are carried over from the supplied project files. The scripts are support/analysis utilities; they do not rerun the language model. Rumman should review, understand, test, and make any needed corrections before committing. Only work he has genuinely reviewed and contributed to should be committed under his account.
