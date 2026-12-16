from pathlib import Path
import sys
import joblib
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

MODEL_DIR = BASE_DIR / "models" / "tfidf_baseline"

from src.preprocessing import preprocess_text
from src.qwen_detector import QwenDetector
from src.features import StylometricFeatures


@st.cache_resource
def load_models():
    vectorizer = joblib.load(MODEL_DIR / "tfidf_vectorizer.joblib")
    logreg = joblib.load(MODEL_DIR / "logreg.joblib")
    linear_svc = joblib.load(MODEL_DIR / "linear_svc.joblib")
    return vectorizer, logreg, linear_svc


@st.cache_resource
def load_qwen():
    return QwenDetector()


st.set_page_config(
    page_title="AI Text Detector",
    page_icon="🔎",
    layout="wide"
)

with st.sidebar:
    st.header("Thông tin dự án")
    st.write("Đề tài: Nhận diện văn bản do AI tạo ra")
    st.write("Ngôn ngữ: Tiếng Việt và tiếng Anh")
    st.write("Mô hình: Logistic Regression, LinearSVC, Qwen 2.5 3B")

    st.divider()
    st.caption(
        "Công cụ phục vụ mục đích nghiên cứu và học tập. "
        "Dự đoán không phải bằng chứng chắc chắn về tác giả."
    )

st.title("AI Text Detector")
st.write(
    "Công cụ thử nghiệm nhận diện văn bản tiếng Việt và tiếng Anh "
    "bằng các mô hình học máy (Logistic Regression, LinearSVC) và mô hình ngôn ngữ lớn (Qwen 2.5 3B)."
)
st.caption(
    "Kết quả chỉ mang tính tham khảo; không thể xác định chắc chắn tác giả của văn bản."
)

try:
    vectorizer, logreg, linear_svc = load_models()
    qwen_detector = load_qwen()
    st.subheader("Nhập văn bản cần kiểm tra")

    if "text_input" not in st.session_state:
        st.session_state.text_input = ""

    col_example, col_clear = st.columns(2)

    with col_example:
        if st.button("Dùng ví dụ"):
            st.session_state.text_input = (
                "Artificial intelligence is increasingly used in education. "
                "It can help students find information, practice skills, and "
                "receive feedback. However, students should still evaluate "
                "the accuracy of the information and develop their own "
                "critical thinking."
            )

    with col_clear:
        if st.button("Xóa nội dung"):
            st.session_state.text_input = ""
            st.rerun()

    text_input = st.text_area(
        "Dán văn bản tiếng Việt hoặc tiếng Anh vào đây:",
        height=200,
        placeholder="Nhập hoặc dán văn bản...",
        key="text_input"
    )

    if text_input.strip():
        word_count = len(text_input.split())
        character_count = len(text_input)
        sentence_count = sum(
            1 for part in text_input.replace("!", ".").replace("?", ".").split(".")
            if part.strip()
        )

        st.caption(
            f"Thống kê: {word_count} từ · {character_count} ký tự · {sentence_count} câu"
        )

    if st.button("Phân tích văn bản"):
        if not text_input.strip():
            st.warning("Bạn hãy nhập văn bản trước.")
        else:
            processed_text = preprocess_text(text_input)
            text_vector = vectorizer.transform([processed_text])

            prediction_logreg = logreg.predict(text_vector)[0]
            probabilities = logreg.predict_proba(text_vector)[0]
            ai_index = list(logreg.classes_).index("AI")
            ai_score = probabilities[ai_index] * 100

            prediction_svc = linear_svc.predict(text_vector)[0]

            st.subheader("Kết quả dự đoán")

            st.metric("Điểm AI theo Logistic Regression", f"{ai_score:.2f}%")
            st.progress(ai_score / 100)

            col1, col2 = st.columns(2)

            with col1:
                with st.container(border=True):
                    st.markdown("### Logistic Regression")

                    if prediction_logreg == "AI":
                        st.warning("Có dấu hiệu do AI tạo ra")
                    else:
                        st.success("Được phân loại là Human")

            with col2:
                with st.container(border=True):
                    st.markdown("### LinearSVC")

                    if prediction_svc == "AI":
                        st.warning("Có dấu hiệu do AI tạo ra")
                    else:
                        st.success("Được phân loại là Human")

            st.divider()
            st.subheader("Qwen 2.5 3B")

            try:
                with st.spinner("Qwen đang phân tích văn bản..."):
                    qwen_result = qwen_detector.predict(text_input)

                if qwen_result["label"] == "AI":
                    st.warning("Qwen: Có dấu hiệu do AI tạo ra")
                elif qwen_result["label"] == "Human":
                    st.success("Qwen: Được phân loại là Human")
                else:
                    st.error("Qwen không trả về nhãn hợp lệ.")

                st.write("**Lý do:**")
                st.write(qwen_result["reason"])

            except Exception as qwen_error:
                st.error(f"Không thể phân tích bằng Qwen: {qwen_error}")

except Exception as e:
    st.error(f"Không tải được mô hình: {e}")