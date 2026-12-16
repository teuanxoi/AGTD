from pathlib import Path
import joblib
import numpy as np

from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from src.data_loader import load_dataset
from src.preprocessing import preprocess_dataframe
from src.features import StylometricFeatures

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models" / "tfidf_baseline"


def train_models():
    train_df = load_dataset("train")
    train_df = preprocess_dataframe(train_df)

    X_train = train_df["text"]
    y_train = train_df["label"]

    # Tăng trọng số cho các mẫu đa chủ đề mới thêm để không bị 25.000 bài báo khoa học áp đảo
    # Đặt trọng số vừa phải (4.0) cho 3.000 mẫu HC3 đa chủ đề để cân bằng với 25.000 bài báo khoa học
    sample_weights = np.ones(len(train_df), dtype=float)
    if "source" in train_df.columns:
        general_mask = train_df["source"] == "hc3-general"
        sample_weights[general_mask] = 4.0

    vectorizer = FeatureUnion([
        ("word_tfidf", TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=50000,
            max_df=0.85,
            min_df=1,
            sublinear_tf=True
        )),
        ("char_tfidf", TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            max_features=50000,
            sublinear_tf=True,
            min_df=1
        )),
        ("style", Pipeline([
            ("extract", StylometricFeatures()),
            ("scale", StandardScaler())
        ]))
    ])

    X_train_tfidf = vectorizer.fit_transform(X_train)

    models = {
        "logreg": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ),
        "linear_svc": LinearSVC(
            class_weight="balanced",
            max_iter=2000,
            random_state=42
        )
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(vectorizer, MODEL_DIR / "tfidf_vectorizer.joblib")

    for name, model in models.items():
        model.fit(X_train_tfidf, y_train, sample_weight=sample_weights)
        joblib.dump(model, MODEL_DIR / f"{name}.joblib")
        print(f"Đã huấn luyện và lưu mô hình: {name}")

    print("\nHoàn thành huấn luyện! Kích thước đặc trưng:", X_train_tfidf.shape)


if __name__ == "__main__":
    train_models()