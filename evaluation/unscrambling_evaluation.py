"""Evaluate saved word-unscrambling predictions against the gold dataset.

Run from the repository root:
    python evaluation/unscrambling_evaluation.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT / "datasets" / "unscrambling.json"
RESULTS_PATH = ROOT / "results" / "unscrambling_experiment_results.json"


def load_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def normalize(text):
    """Normalize a model output for exact-word comparison."""
    return str(text).strip().lower().strip('"\'`.,!?;: ')


def evaluate_predictions(predictions, gold_by_id):
    correct = 0
    invalid = 0
    total = len(predictions)

    for item in predictions:
        gold = normalize(gold_by_id[item["id"]])
        prediction = normalize(item.get("prediction", ""))
        if not prediction:
            invalid += 1
        if prediction == gold:
            correct += 1

    accuracy = (correct / total * 100) if total else 0.0
    return {"correct": correct, "total": total, "accuracy": accuracy, "invalid": invalid}


def main():
    dataset = load_json(DATASET_PATH)
    results = load_json(RESULTS_PATH)
    gold_by_id = {item["id"]: item["answer"] for item in dataset["test_items"]}

    print(f"Dataset test items: {len(gold_by_id)}")
    for name, record in results["results"].items():
        metrics = evaluate_predictions(record["predictions"], gold_by_id)
        print(
            f"{name:14s} {metrics['correct']:2d}/{metrics['total']}: "
            f"{metrics['accuracy']:.1f}% (empty outputs: {metrics['invalid']})"
        )


if __name__ == "__main__":
    main()
