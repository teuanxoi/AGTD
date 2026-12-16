
from pathlib import Path
import json
import joblib

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    classification_report
)

from src.data_loader import load_dataset
from src.preprocessing import preprocess_dataframe


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models" / "tfidf_baseline"
OUTPUT_DIR = BASE_DIR / "outputs" / "tfidf_baseline"

LABELS = ["AI", "Human"]



def evaluate_model(model, vectorizer, df, model_name, split):
    df = preprocess_dataframe(df)

    X = vectorizer.transform(df["text"])
    y_true = df["label"]
    y_pred = model.predict(X)

    ai_index = list(model.classes_).index("AI")

    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X)[:, ai_index]
    else:
        y_score = model.decision_function(X)
        if model.classes_[1] != "AI":
            y_score = -y_score

    y_true_binary = (y_true == "AI").astype(int)

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted")),
        "roc_auc": float(roc_auc_score(y_true_binary, y_score))
    }

    print(f"\n{'=' * 50}")
    print(f"Model: {model_name} | Dataset: {split}")
    print("=" * 50)

    for metric, value in metrics.items():
        print(f"{metric}: {value:.6f}")

    print("\nClassification Report:")
    print(classification_report(
        y_true,
        y_pred,
        labels=LABELS,
        zero_division=0
    ))

    # Đánh giá riêng từng nguồn dữ liệu
    if "source" in df.columns:
        print("\n===== SOURCE-LEVEL EVALUATION =====")

        for source, group in df.groupby("source"):
            source_metrics = classification_report(
                group["label"],
                model.predict(vectorizer.transform(group["text"])),
                labels=LABELS,
                output_dict=True,
                zero_division=0
            )

            print(f"\nSource: {source}")
            print(f"Samples: {len(group)}")
            print(f"Accuracy: {source_metrics['accuracy']:.6f}")
            print(f"F1 AI: {source_metrics['AI']['f1-score']:.6f}")
            print(f"F1 Human: {source_metrics['Human']['f1-score']:.6f}")

    return metrics

def evaluate_all():
    vectorizer = joblib.load(
        MODEL_DIR / "tfidf_vectorizer.joblib"
    )

    models = {
        "logreg": joblib.load(MODEL_DIR / "logreg.joblib"),
        "linear_svc": joblib.load(MODEL_DIR / "linear_svc.joblib")
    }

    results = {}

    for split in ["validation", "test"]:
        df = load_dataset(split)
        results[split] = {}

        for model_name, model in models.items():
            results[split][model_name] = evaluate_model(
                model,
                vectorizer,
                df,
                model_name,
                split
            )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = OUTPUT_DIR / "metrics.json"

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, ensure_ascii=False)

    print(f"\nĐã lưu kết quả tại: {output_file}")


if __name__ == "__main__":
    evaluate_all()
