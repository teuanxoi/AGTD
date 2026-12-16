
from pathlib import Path
import joblib


from src.preprocessing import preprocess_text
from src.features import StylometricFeatures


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models" / "tfidf_baseline"


class AIDetector:
    def __init__(self):
        vectorizer_path = MODEL_DIR / "tfidf_vectorizer.joblib"

        self.vectorizer = joblib.load(vectorizer_path)

        self.models = {
            "logreg": joblib.load(MODEL_DIR / "logreg.joblib"),
            "linear_svc": joblib.load(MODEL_DIR / "linear_svc.joblib")
        }

    def predict(self, text, model_name="logreg"):
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Văn bản đầu vào không được để trống.")

        if model_name not in self.models:
            raise ValueError(
                f"Mô hình không hợp lệ: {model_name}. "
                f"Các mô hình hiện có: {list(self.models.keys())}"
            )

        processed_text = preprocess_text(text)

        X = self.vectorizer.transform([processed_text])

        model = self.models[model_name]

        prediction = model.predict(X)[0]

        result = {
            "label": prediction,
            "model": model_name
        }

        # Logistic Regression có thể cung cấp xác suất dự đoán
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(X)[0]

            result["probabilities"] = {
                label: float(probabilities[index])
                for index, label in enumerate(model.classes_)
            }

        # LinearSVC không cung cấp predict_proba
        else:
            decision_score = float(model.decision_function(X)[0])

            result["decision_score"] = decision_score

        return result


if __name__ == "__main__":
    detector = AIDetector()

    sample_text = """
    Artificial intelligence is changing the way people learn,
    work, and communicate in modern society.
    """

    for model_name in ["logreg", "linear_svc"]:
        result = detector.predict(sample_text, model_name)

        print(f"\nModel: {result['model']}")
        print(f"Prediction: {result['label']}")
        print(result)
