import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.svm import LinearSVC

from src.data_loader import load_dataset
from src.preprocessing import preprocess_dataframe
from src.train_ml import build_vectorizer

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
OUT_DIR = BASE_DIR / "outputs" / "ablation"
FIG_DIR = BASE_DIR / "results" / "figures"

CONFIGS = [
    {"name": "C1_word", "use_char": False, "use_style": False, "use_hc3": False, "hc3_weight": 0.0, "style_weight": 0.0},
    {"name": "C2_word_char", "use_char": True, "use_style": False, "use_hc3": False, "hc3_weight": 0.0, "style_weight": 0.0},
    {"name": "C3_word_char_style", "use_char": True, "use_style": True, "use_hc3": False, "hc3_weight": 0.0, "style_weight": 0.3},
    {"name": "C4_hc3_w1", "use_char": True, "use_style": True, "use_hc3": True, "hc3_weight": 1.0, "style_weight": 0.3},
    {"name": "C5_hc3_w2", "use_char": True, "use_style": True, "use_hc3": True, "hc3_weight": 2.0, "style_weight": 0.3},
    {"name": "C6_hc3_w4", "use_char": True, "use_style": True, "use_hc3": True, "hc3_weight": 4.0, "style_weight": 0.3},
]


def score_split(model, X_vec, y_true):
    y_pred = model.predict(X_vec)
    ai_idx = list(model.classes_).index("AI")
    if hasattr(model, "predict_proba"):
        y_score = model.predict_proba(X_vec)[:, ai_idx]
    else:
        y_score = model.decision_function(X_vec)
        if model.classes_[1] != "AI":
            y_score = -y_score

    y_bin = (y_true == "AI").astype(int)
    roc = float(roc_auc_score(y_bin, y_score)) if y_bin.nunique() == 2 else None
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro")),
        "roc_auc": roc,
    }


def save_ablation_plot(results):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    names = [r["name"] for r in results]
    lr_f1 = [r["test"]["logreg"]["f1_macro"] for r in results]
    svc_f1 = [r["test"]["linear_svc"]["f1_macro"] for r in results]

    x = np.arange(len(names))
    w = 0.36
    fig, ax = plt.subplots(figsize=(9, 4.8))
    b1 = ax.bar(x - w / 2, lr_f1, w, label="Logistic Regression")
    b2 = ax.bar(x + w / 2, svc_f1, w, label="LinearSVC")

    low = max(0.0, min(lr_f1 + svc_f1) - 0.02)
    ax.set_ylim(low, 1.005)
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=20, ha="right")
    ax.set_ylabel("Macro-F1 (Test)")
    ax.set_title("Ablation Study trên tập Test FAIDSet")
    ax.legend()
    ax.bar_label(b1, fmt="%.4f", fontsize=8, padding=2)
    ax.bar_label(b2, fmt="%.4f", fontsize=8, padding=2)
    fig.tight_layout()

    out_path = FIG_DIR / "ablation_test_f1.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return str(out_path.relative_to(BASE_DIR).as_posix())


def main():
    backup_path = DATA_DIR / "train_backup.csv"
    train_hc3 = preprocess_dataframe(load_dataset("train"), deduplicate=True)
    if backup_path.exists():
        train_base = preprocess_dataframe(pd.read_csv(backup_path), deduplicate=True)
    else:
        train_base = (
            train_hc3[train_hc3["source"] != "hc3-general"].reset_index(drop=True)
            if "source" in train_hc3.columns else train_hc3
        )

    val_df = preprocess_dataframe(load_dataset("validation"))
    test_df = preprocess_dataframe(load_dataset("test"))

    gpt_human_mask = None
    if "source" in test_df.columns:
        gpt_human_mask = test_df["source"].isin(["human-text", "gpt-text"]).to_numpy(dtype=bool, na_value=False)

    results = []
    for cfg in CONFIGS:
        print(f"\n--- Đang chạy {cfg['name']} ---")
        df_tr = train_hc3 if cfg["use_hc3"] else train_base
        weights = np.ones(len(df_tr), dtype=float)
        if cfg["use_hc3"] and "source" in df_tr.columns and cfg["hc3_weight"] != 1.0:
            mask = (df_tr["source"] == "hc3-general").to_numpy(dtype=bool, na_value=False)
            weights[mask] = cfg["hc3_weight"]

        vec = build_vectorizer(
            use_char=cfg["use_char"],
            use_style=cfg["use_style"],
            style_weight=cfg["style_weight"],
        )
        X_tr = vec.fit_transform(df_tr["text"])
        X_val = vec.transform(val_df["text"])
        X_test = vec.transform(test_df["text"])

        entry = {
            **cfg,
            "feature_dim": int(X_tr.shape[1]),
            "train_samples": int(len(df_tr)),
            "val": {},
            "test": {},
            "test_gpt_human": {},
        }

        models = {
            "logreg": LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
            "linear_svc": LinearSVC(class_weight="balanced", max_iter=2000, random_state=42),
        }
        for m_name, clf in models.items():
            clf.fit(X_tr, df_tr["label"], sample_weight=weights)
            entry["val"][m_name] = score_split(clf, X_val, val_df["label"])
            entry["test"][m_name] = score_split(clf, X_test, test_df["label"])
            if gpt_human_mask is not None and gpt_human_mask.any():
                entry["test_gpt_human"][m_name] = score_split(
                    clf, X_test[gpt_human_mask], test_df.loc[gpt_human_mask, "label"]
                )
            v = entry["val"][m_name]
            t = entry["test"][m_name]
            print(
                f"  {m_name:10s} | Val F1: {v['f1_macro']:.4f} "
                f"| Test Acc: {t['accuracy']:.4f} | Test F1: {t['f1_macro']:.4f} "
                f"| AUC: {t['roc_auc']:.4f}"
            )

        results.append(entry)

    fig_path = save_ablation_plot(results)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file = OUT_DIR / "ablation_results.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump({"figure": fig_path, "configs": results}, f, indent=2, ensure_ascii=False)

    print(f"\nĐã lưu kết quả ablation: {out_file}")
    print(f"Đã lưu biểu đồ: {fig_path}")


if __name__ == "__main__":
    main()