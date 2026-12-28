import argparse
import json
from pathlib import Path
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)

from src.data_loader import load_dataset
from src.preprocessing import preprocess_dataframe
from src.qwen_detector import MODEL_NAME, QwenDetector

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "outputs" / "qwen"
LABELS = ["AI", "Human"]


def evaluate_split(
    detector: QwenDetector,
    split: str,
    max_samples: int = 100,
    include_reason: bool = False,
) -> dict:
    df = preprocess_dataframe(load_dataset(split))

    if max_samples and max_samples > 0:
        half = max_samples // 2
        ai_df = df[df["label"] == "AI"]
        human_df = df[df["label"] == "Human"]
        ai_samples = ai_df.sample(n=min(half, len(ai_df)), random_state=42)
        human_samples = human_df.sample(n=min(half, len(human_df)), random_state=42)
        df = pd.concat([ai_samples, human_samples])
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    print(f"\n[{split}] Phân bố nhãn mẫu đánh giá: {df['label'].value_counts().to_dict()}")

    y_true = []
    y_pred = []
    records = []

    for idx, row in df.iterrows():
        actual = str(row["label"])
        source = str(row["source"]) if "source" in df.columns else "unknown"
        error_msg = None
        raw = ""

        try:
            res = detector.predict(row["text"], include_reason=include_reason)
            pred = res["label"]
            raw = res["response"]
        except Exception as exc:
            pred = "Invalid"
            error_msg = str(exc)

        y_true.append(actual)
        y_pred.append(pred)
        records.append({
            "index": int(idx),
            "source": source,
            "actual": actual,
            "predicted": pred,
            "raw": raw,
            "error": error_msg,
        })

        print(f"{split}: {idx + 1}/{len(df)} | Source: {source:13s} | Actual: {actual:5s} | Predicted: {pred}")

    confusion = {
        "human_as_human": sum(1 for a, p in zip(y_true, y_pred) if a == "Human" and p == "Human"),
        "human_as_ai": sum(1 for a, p in zip(y_true, y_pred) if a == "Human" and p == "AI"),
        "human_invalid": sum(1 for a, p in zip(y_true, y_pred) if a == "Human" and p == "Invalid"),
        "ai_as_human": sum(1 for a, p in zip(y_true, y_pred) if a == "AI" and p == "Human"),
        "ai_as_ai": sum(1 for a, p in zip(y_true, y_pred) if a == "AI" and p == "AI"),
        "ai_invalid": sum(1 for a, p in zip(y_true, y_pred) if a == "AI" and p == "Invalid"),
    }

    by_source = {}
    for src in sorted({r["source"] for r in records}):
        sub = [r for r in records if r["source"] == src]
        correct = sum(1 for r in sub if r["actual"] == r["predicted"])
        by_source[src] = {
            "samples": len(sub),
            "correct": correct,
            "invalid": sum(1 for r in sub if r["predicted"] == "Invalid"),
            "accuracy": float(correct / len(sub)) if sub else 0.0,
        }

    metrics = {
        "model": detector.model_name,
        "samples": len(y_true),
        "invalid": sum(1 for p in y_pred if p == "Invalid"),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision_macro": float(precision_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)),
        "f1_ai": float(f1_score(y_true, y_pred, labels=["AI"], average="macro", zero_division=0)),
        "f1_human": float(f1_score(y_true, y_pred, labels=["Human"], average="macro", zero_division=0)),
        "confusion": confusion,
        "by_source": by_source,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    pred_file = OUTPUT_DIR / f"predictions_qwen3b_{split}.jsonl"
    with open(pred_file, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\nKết quả Qwen trên {split}:")
    print(json.dumps(metrics, indent=2, ensure_ascii=False))
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, labels=LABELS, zero_division=0, digits=4))

    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=100, help="Tổng số mẫu cân bằng (0 = toàn bộ)")
    parser.add_argument("--splits", nargs="+", default=["test"])
    parser.add_argument("--model", type=str, default=MODEL_NAME)
    parser.add_argument("--with-reason", action="store_true")
    args = parser.parse_args()

    detector = QwenDetector(model_name=args.model)
    results = {}
    for split in args.splits:
        results[split] = evaluate_split(
            detector,
            split=split,
            max_samples=args.samples,
            include_reason=args.with_reason,
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_file = OUTPUT_DIR / "metrics_qwen3b.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4, ensure_ascii=False)
    print(f"\nĐã lưu kết quả tại: {output_file}")


if __name__ == "__main__":
    main()