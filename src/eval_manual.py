import argparse
import json
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from src.features import ArrayClipper, StylometricFeatures  # noqa: F401 - hỗ trợ unpickle pipeline
from src.preprocessing import preprocess_dataframe
from src.qwen_detector import QwenDetector

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models" / "tfidf_baseline"
MANUAL_PATH = BASE_DIR / "results" / "manual_test_cases.csv"
OUT_DIR = BASE_DIR / "outputs" / "manual_eval"
FIG_DIR = BASE_DIR / "results" / "figures"

FAIDSET_METRICS_PATH = BASE_DIR / "outputs" / "tfidf_baseline" / "metrics.json"
QWEN_METRICS_PATH = BASE_DIR / "outputs" / "qwen" / "metrics_qwen3b.json"


def summarize(y_true, y_pred):
    valid_pairs = [(t, p) for t, p in zip(y_true, y_pred) if p in {"AI", "Human"}]
    invalid = len(y_true) - len(valid_pairs)
    if not valid_pairs:
        return {
            "samples": int(len(y_true)),
            "valid": 0,
            "invalid": int(invalid),
            "correct": 0,
            "accuracy": None,
            "f1_macro": None,
        }

    yt = [t for t, _ in valid_pairs]
    yp = [p for _, p in valid_pairs]
    correct = sum(1 for t, p in valid_pairs if t == p)
    f1 = (
        float(f1_score(yt, yp, labels=["AI", "Human"], average="macro", zero_division=0))
        if len(set(yt)) == 2
        else None
    )
    return {
        "samples": int(len(y_true)),
        "valid": int(len(yt)),
        "invalid": int(invalid),
        "correct": int(correct),
        "accuracy": float(accuracy_score(yt, yp)),
        "f1_macro": f1,
    }


def save_ood_chart(overall: dict):
    model_labels = {
        "logreg": "LogReg",
        "linear_svc": "LinearSVC",
        "qwen3b": "Qwen 2.5 3B",
    }
    in_domain = {}
    if FAIDSET_METRICS_PATH.exists():
        ml_meta = json.loads(FAIDSET_METRICS_PATH.read_text(encoding="utf-8"))
        for k in ("logreg", "linear_svc"):
            if k in ml_meta.get("test", {}):
                in_domain[k] = ml_meta["test"][k]["f1_macro"]
    if QWEN_METRICS_PATH.exists():
        qm = json.loads(QWEN_METRICS_PATH.read_text(encoding="utf-8"))
        if "test" in qm:
            in_domain["qwen3b"] = qm["test"]["f1_macro"]

    keys = [k for k in ("logreg", "linear_svc", "qwen3b") if k in overall and overall[k]["f1_macro"] is not None]
    if not keys or not all(k in in_domain for k in keys):
        return None

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    x = np.arange(len(keys))
    w = 0.35
    in_vals = [in_domain[k] for k in keys]
    ood_vals = [overall[k]["f1_macro"] for k in keys]

    fig, ax = plt.subplots(figsize=(7, 4.6))
    b1 = ax.bar(x - w / 2, in_vals, w, label="FAIDSet Test (In-Domain)")
    b2 = ax.bar(x + w / 2, ood_vals, w, label="Manual Test (Out-of-Domain)")
    ax.set_ylim(0, 1.12)
    ax.set_xticks(x)
    ax.set_xticklabels([model_labels[k] for k in keys])
    ax.set_ylabel("Macro-F1")
    ax.set_title("So sánh hiệu năng Trong miền (FAIDSet) vs Ngoài miền (Manual)")
    ax.legend()
    ax.bar_label(b1, fmt="%.3f", fontsize=9, padding=2)
    ax.bar_label(b2, fmt="%.3f", fontsize=9, padding=2)
    fig.tight_layout()

    out_path = FIG_DIR / "ood_comparison.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return str(out_path.relative_to(BASE_DIR).as_posix())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-qwen", action="store_true")
    args = parser.parse_args()

    raw = pd.read_csv(MANUAL_PATH, encoding="utf-8-sig")
    if not {"text", "label"}.issubset(raw.columns):
        raise ValueError("manual_test_cases.csv cần có các cột: id,text,label,language,domain,note")

    df = preprocess_dataframe(raw)
    invalid_labels = sorted(set(df["label"]) - {"AI", "Human"})
    if invalid_labels:
        raise ValueError(f"Cột label chỉ nhận 'AI' hoặc 'Human'. Đang có: {invalid_labels}")

    vectorizer = joblib.load(MODEL_DIR / "tfidf_vectorizer.joblib")
    logreg = joblib.load(MODEL_DIR / "logreg.joblib")
    linear_svc = joblib.load(MODEL_DIR / "linear_svc.joblib")

    X = vectorizer.transform(df["text"])
    ai_idx = list(logreg.classes_).index("AI")
    df["logreg_ai_prob"] = logreg.predict_proba(X)[:, ai_idx]
    df["logreg_pred"] = logreg.predict(X)

    svc_scores = linear_svc.decision_function(X)
    if linear_svc.classes_[1] != "AI":
        svc_scores = -svc_scores
    df["svc_score"] = svc_scores
    df["svc_pred"] = linear_svc.predict(X)

    model_cols = {"logreg": "logreg_pred", "linear_svc": "svc_pred"}

    if args.with_qwen:
        detector = QwenDetector()
        qwen_preds = []
        for idx, text in enumerate(df["text"], 1):
            try:
                res = detector.predict(text, include_reason=False)
                qwen_preds.append(res["label"])
            except Exception as exc:
                print(f"Mẫu {idx} lỗi Qwen: {exc}")
                qwen_preds.append("Invalid")
            print(f"Qwen: {idx}/{len(df)} -> {qwen_preds[-1]}")
        df["qwen_pred"] = qwen_preds
        model_cols["qwen3b"] = "qwen_pred"

    summary = {"overall": {}, "by_group": {}, "by_language": {}, "by_domain": {}, "figure": None}
    y_true_all = df["label"].tolist()
    for m_name, col in model_cols.items():
        summary["overall"][m_name] = summarize(y_true_all, df[col].tolist())

    if "language" in df.columns:
        for lang, group in df.groupby("language"):
            summary["by_language"][str(lang)] = {
                m_name: summarize(group["label"].tolist(), group[col].tolist())
                for m_name, col in model_cols.items()
            }

    if "domain" in df.columns:
        for dom, group in df.groupby("domain"):
            summary["by_domain"][str(dom)] = {
                m_name: summarize(group["label"].tolist(), group[col].tolist())
                for m_name, col in model_cols.items()
            }

    if {"language", "domain"}.issubset(df.columns):
        for (lang, dom), group in df.groupby(["language", "domain"]):
            key = f"{lang}_{dom}"
            summary["by_group"][key] = {
                m_name: summarize(group["label"].tolist(), group[col].tolist())
                for m_name, col in model_cols.items()
            }

    summary["figure"] = save_ood_chart(summary["overall"])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT_DIR / "manual_predictions.csv", index=False, encoding="utf-8-sig")
    with open(OUT_DIR / "manual_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n=== KẾT QUẢ NGOÀI MIỀN (MANUAL TEST) ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()