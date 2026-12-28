import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.data_loader import load_dataset
from src.features import ArrayClipper, StylometricFeatures
from src.preprocessing import preprocess_dataframe

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"
DEFAULT_MODEL_DIR = BASE_DIR / "models" / "tfidf_baseline"


def build_vectorizer(use_char: bool = True, use_style: bool = True, style_weight: float = 0.3):
    transformers = [
        ("word_tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=50000,
            max_df=0.85,
            min_df=2,
            sublinear_tf=True,
        )),
    ]
    weights = {"word_tfidf": 1.0}

    if use_char:
        transformers.append(("char_tfidf", TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            max_features=50000,
            min_df=2,
            sublinear_tf=True,
        )))
        weights["char_tfidf"] = 1.0

    if use_style:
        transformers.append(("style", Pipeline([
            ("extract", StylometricFeatures()),
            ("scale", StandardScaler()),
            ("clip", ArrayClipper(-5.0, 5.0)),
        ])))
        weights["style"] = style_weight

    return FeatureUnion(transformers, transformer_weights=weights)


def train_models(
    use_hc3: bool = True,
    hc3_weight: float = 2.0,
    style_weight: float = 0.3,
    model_dir: Path = DEFAULT_MODEL_DIR,
):
    if use_hc3:
        train_df = load_dataset("train")
    else:
        backup_path = DATA_DIR / "train_backup.csv"
        if backup_path.exists():
            train_df = pd.read_csv(backup_path)
        else:
            df = load_dataset("train")
            train_df = df[df["source"] != "hc3-general"].copy() if "source" in df.columns else df

    train_df = preprocess_dataframe(train_df, deduplicate=True)
    X_train = train_df["text"]
    y_train = train_df["label"]

    sample_weights = np.ones(len(train_df), dtype=float)
    hc3_mask = np.zeros(len(train_df), dtype=bool)
    if use_hc3 and "source" in train_df.columns:
        hc3_mask = (train_df["source"] == "hc3-general").to_numpy(dtype=bool, na_value=False)
        sample_weights[hc3_mask] = hc3_weight

    vectorizer = build_vectorizer(use_char=True, use_style=True, style_weight=style_weight)
    X_train_vec = vectorizer.fit_transform(X_train)

    models = {
        "logreg": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
        ),
        "linear_svc": LinearSVC(
            class_weight="balanced",
            max_iter=2000,
            random_state=42,
        ),
    }

    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, model_dir / "tfidf_vectorizer.joblib")

    for name, model in models.items():
        model.fit(X_train_vec, y_train, sample_weight=sample_weights)
        joblib.dump(model, model_dir / f"{name}.joblib")
        print(f"Đã huấn luyện và lưu mô hình: {name}")

    meta = {
        "use_hc3": use_hc3,
        "hc3_weight": float(hc3_weight) if use_hc3 else 0.0,
        "style_weight": float(style_weight),
        "feature_dim": int(X_train_vec.shape[1]),
        "train_samples": int(len(train_df)),
        "label_counts": {str(k): int(v) for k, v in y_train.value_counts().items()},
        "source_counts": (
            {str(k): int(v) for k, v in train_df["source"].value_counts().items()}
            if "source" in train_df.columns else {}
        ),
        "effective_hc3_share": float(sample_weights[hc3_mask].sum() / sample_weights.sum()) if use_hc3 else 0.0,
    }
    with open(model_dir / "model_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print("\nHoàn thành huấn luyện!")
    print(json.dumps(meta, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-hc3", action="store_true")
    parser.add_argument("--hc3-weight", type=float, default=2.0)
    parser.add_argument("--style-weight", type=float, default=0.3)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_MODEL_DIR)
    args = parser.parse_args()

    train_models(
        use_hc3=not args.no_hc3,
        hc3_weight=args.hc3_weight,
        style_weight=args.style_weight,
        model_dir=args.out_dir,
    )