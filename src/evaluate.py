from pathlib import Path
import json
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    roc_curve,
    classification_report,
    confusion_matrix,
)

from src.data_loader import load_dataset
from src.preprocessing import preprocess_dataframe
from src.features import ArrayClipper, StylometricFeatures  # noqa: F401 - hỗ trợ unpickle pipeline

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models" / "tfidf_baseline"
OUTPUT_DIR = BASE_DIR / "outputs" / "tfidf_baseline"
FIG_DIR = BASE_DIR / "results" / "figures"

LABELS = ["AI", "Human"]


def get_ai_scores(model, X):
    ai_index = list(model.classes_).index("AI")
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, ai_index]
    scores = model.decision_function(X)
    if model.classes_[1] != "AI":
        scores = -scores
    return scores


def save_confusion_matrix_plot(cm, model_name, split):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=LABELS,
        yticklabels=LABELS,
        ax=ax,
    )
    ax.set_xlabel("Nhãn dự đoán")
    ax.set_ylabel("Nhãn thực tế")
    ax.set_title(f"Confusion Matrix - {model_name} ({split})")
    fig.tight_layout()
    out_path = FIG_DIR / f"cm_{split}_{model_name}.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return str(out_path.relative_to(BASE_DIR).as_posix())


def save_roc_comparison_plot(roc_data, split):
    if not roc_data:
        return None
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 4.8))
    for model_name, (fpr, tpr, auc_val) in roc_data.items():
        ax.plot(fpr, tpr, linewidth=2, label=f"{model_name} (AUC = {auc_val:.4f})")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1, label="Random")
    ax.set_xlabel("False Positive Rate (Human → AI)")
    ax.set_ylabel("True Positive Rate (AI → AI)")
    ax.set_title(f"ROC Curve - {split}")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out_path = FIG_DIR / f"roc_{split}.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return str(out_path.relative_to(BASE_DIR).as_posix())


def evaluate_model(model, vectorizer, df, model_name, split):
    df = preprocess_dataframe(df)

    X = vectorizer.transform(df["text"])
    y_true = df["label"]
    y_pred = model.predict(X)
    y_score = get_ai_scores(model, X)
    y_true_binary = (y_true == "AI").astype(int)

    roc_auc = None
    roc_entry = None
    if y_true_binary.nunique() == 2:
        roc_auc = float(roc_auc_score(y_true_binary, y_score))
        fpr, tpr, _ = roc_curve(y_true_binary, y_score)
        roc_entry = (fpr, tpr, roc_auc)

    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    fig_path = save_confusion_matrix_plot(cm, model_name, split)
    report_dict = classification_report(
        y_true, y_pred, labels=LABELS, output_dict=True, zero_division=0
    )

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted")),
        "roc_auc": roc_auc,
        "per_class": {
            lbl: {
                "precision": float(report_dict[lbl]["precision"]),
                "recall": float(report_dict[lbl]["recall"]),
                "f1": float(report_dict[lbl]["f1-score"]),
                "support": int(report_dict[lbl]["support"]),
            }
            for lbl in LABELS
        },
        "confusion_matrix": {
            "labels": LABELS,
            "matrix": cm.tolist(),
        },
        "confusion_figure": fig_path,
        "by_source": {},
    }

    print(f"\n{'=' * 50}")
    print(f"Model: {model_name} | Dataset: {split}")
    print("=" * 50)
    print(f"accuracy:    {metrics['accuracy']:.6f}")
    print(f"f1_macro:    {metrics['f1_macro']:.6f}")
    print(f"f1_weighted: {metrics['f1_weighted']:.6f}")
    print(f"roc_auc:     {roc_auc:.6f}" if roc_auc is not None else "roc_auc:     N/A")
    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, labels=LABELS, zero_division=0, digits=4))

    if "source" in df.columns:
        print("===== SOURCE-LEVEL EVALUATION =====")
        for source in sorted(df["source"].dropna().unique()):
            mask = (df["source"] == source).to_numpy(dtype=bool, na_value=False)
            grp_true = y_true.to_numpy()[mask]
            grp_pred = y_pred[mask]
            acc = float(accuracy_score(grp_true, grp_pred))
            pred_ai = int((grp_pred == "AI").sum())
            pred_human = int((grp_pred == "Human").sum())
            metrics["by_source"][str(source)] = {
                "samples": int(len(grp_true)),
                "accuracy": acc,
                "pred_ai": pred_ai,
                "pred_human": pred_human,
            }
            print(
                f"Source: {source:14s} | Samples: {len(grp_true):4d} "
                f"| Acc: {acc:.4f} | Pred AI: {pred_ai:4d} | Pred Human: {pred_human:4d}"
            )

    return metrics, roc_entry


def evaluate_all():
    vectorizer = joblib.load(MODEL_DIR / "tfidf_vectorizer.joblib")
    models = {
        "logreg": joblib.load(MODEL_DIR / "logreg.joblib"),
        "linear_svc": joblib.load(MODEL_DIR / "linear_svc.joblib"),
    }

    meta_path = MODEL_DIR / "model_meta.json"
    model_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}

    results = {"model_meta": model_meta, "roc_figures": {}}

    for split in ["validation", "test"]:
        df = load_dataset(split)
        results[split] = {}
        roc_data = {}

        for model_name, model in models.items():
            metrics, roc_entry = evaluate_model(model, vectorizer, df, model_name, split)
            results[split][model_name] = metrics
            if roc_entry is not None:
                roc_data[model_name] = roc_entry

        roc_fig = save_roc_comparison_plot(roc_data, split)
        if roc_fig:
            results["roc_figures"][split] = roc_fig

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_file = OUTPUT_DIR / "metrics.json"
    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, ensure_ascii=False)

    print(f"\nĐã lưu kết quả tại: {output_file}")
    print(f"Đã lưu biểu đồ tại: {FIG_DIR}")


if __name__ == "__main__":
    evaluate_all()