"""Generate word-unscrambling accuracy graphs and error examples.

Run from the repository root:
    python experiments/unscrambling_analysis.py
Requires matplotlib:
    pip install matplotlib
"""
import json
from pathlib import Path
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "unscrambling_experiment_results.json"
GRAPH_DIR = ROOT / "results" / "graphs"


def main():
    with RESULTS.open("r", encoding="utf-8") as file:
        data = json.load(file)

    GRAPH_DIR.mkdir(parents=True, exist_ok=True)
    names = ["Zero-shot", "One-shot", "Five-shot", "Prompt ablation"]
    keys = ["zero_shot", "one_shot", "five_shot", "prompt_ablation"]
    scores = [data["results"][key]["accuracy"] for key in keys]

    plt.figure(figsize=(8, 5))
    bars = plt.bar(names, scores)
    plt.ylabel("Accuracy (%)")
    plt.title("Word-Unscrambling Accuracy by Prompt Setting")
    plt.ylim(0, max(scores) + 8)
    plt.xticks(rotation=12)
    for bar, score in zip(bars, scores):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.4,
                 f"{score:.0f}%", ha="center", va="bottom")
    plt.tight_layout()
    plt.savefig(GRAPH_DIR / "unscrambling_accuracy.png", dpi=200)
    plt.close()

    # A focused comparison of the five-shot baseline and revised prompt.
    plt.figure(figsize=(6, 5))
    labels = ["Five-shot baseline", "Revised prompt"]
    values = [data["results"]["five_shot"]["accuracy"],
              data["results"]["prompt_ablation"]["accuracy"]]
    bars = plt.bar(labels, values)
    plt.ylabel("Accuracy (%)")
    plt.title("Prompt Wording Ablation")
    plt.ylim(0, max(values) + 8)
    for bar, score in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.4,
                 f"{score:.0f}%", ha="center", va="bottom")
    plt.tight_layout()
    plt.savefig(GRAPH_DIR / "prompt_ablation.png", dpi=200)
    plt.close()

    # Print representative five-shot errors from the saved predictions.
    errors = [item for item in data["results"]["five_shot"]["predictions"]
              if not item.get("correct", False)]
    print(f"Five-shot errors: {len(errors)}")
    for item in errors[:5]:
        print(
            f"{item['id']}: scrambled={item['scrambled']}, "
            f"expected={item['gold']}, predicted={item['prediction']}"
        )


if __name__ == "__main__":
    main()
