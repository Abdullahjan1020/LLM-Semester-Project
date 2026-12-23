import re

LABELS = ("positive", "negative", "neutral")

def normalize_prediction(raw):
    text = str(raw).strip().lower()
    text = re.sub(r"[*\"'`]", "", text).strip(" .!\n\t")
    text = re.sub(r"^(sentiment|label|answer)\s*:\s*", "", text)
    text = re.sub(r"^the sentiment( of (this|the) (text|sentence))? is\s+", "", text)
    text = text.strip(" .!")
    return text if text in LABELS else "invalid"   # never guess

def evaluate(test_items, predictions):
    """predictions: {item_id: raw model output}"""
    results = []
    for item in test_items:
        raw = predictions[item["id"]]   # error if a prediction is missing
        norm = normalize_prediction(raw)
        results.append({"id": item["id"], "text": item["text"],
                        "gold": item["label"], "raw_prediction": raw,
                        "prediction": norm, "correct": norm == item["label"]})
    correct = sum(r["correct"] for r in results)
    return {"accuracy": correct / len(results), "correct": correct,
            "total": len(results), "results": results}
