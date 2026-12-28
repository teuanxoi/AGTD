import html
import re
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))

from src.features import ArrayClipper, StylometricFeatures, split_sentences  # noqa: F401
from src.preprocessing import preprocess_text
from src.qwen_detector import QwenDetector

MODEL_DIR = BASE_DIR / "models" / "tfidf_baseline"

EXAMPLES = {
    "Ví dụ học thuật": (
        "Nghiên cứu này tập trung vào việc phát triển mô hình nhận diện văn bản "
        "tự động dựa trên kết hợp đặc trưng từ vựng và văn phong. Kết quả thực nghiệm "
        "cho thấy phương pháp đề xuất cải thiện độ chính xác đáng kể so với mô hình "
        "cơ sở trên tập dữ liệu kiểm thử. Hướng phát triển tiếp theo là mở rộng "
        "dữ liệu đa lĩnh vực nhằm tăng khả năng tổng quát hóa."
    ),
    "Ví dụ đời thường": (
        "Sáng nay trời mưa lất phất nên đường vào khu Cầu Giấy kẹt cứng hơn mọi ngày. "
        "Mình ghé vội quán quen đầu ngõ mua ổ bánh mì rồi chạy thẳng lên thư viện ôn bài "
        "vì tuần này cả nhóm phải nộp xong báo cáo lẫn slide thuyết trình."
    ),
}



@st.cache_resource
def load_models():
    vectorizer = joblib.load(MODEL_DIR / "tfidf_vectorizer.joblib")
    logreg = joblib.load(MODEL_DIR / "logreg.joblib")
    linear_svc = joblib.load(MODEL_DIR / "linear_svc.joblib")
    return vectorizer, logreg, linear_svc


@st.cache_resource
def load_qwen():
    return QwenDetector()


def explain_word_contributions(text: str, vectorizer, logreg, top_k: int = 8):
    """Tính đóng góp từng n-gram từ word_tfidf đẩy log-odds về AI (+) hay Human (-)."""
    offset = 0
    word_vec = None
    word_weight = 1.0
    t_weights = getattr(vectorizer, "transformer_weights", None) or {}

    for name, trans in vectorizer.transformer_list:
        if name == "word_tfidf":
            word_vec = trans
            word_weight = float(t_weights.get(name, 1.0))
            break
        if hasattr(trans, "vocabulary_"):
            offset += len(trans.vocabulary_)
        elif hasattr(trans, "get_feature_names_out"):
            offset += len(trans.get_feature_names_out())
        else:
            offset += trans.transform([""]).shape[1]

    if word_vec is None:
        return html.escape(text), [], []

    row = word_vec.transform([text])
    feature_names = word_vec.get_feature_names_out()
    n_word = len(feature_names)

    coef = logreg.coef_[0]
    ai_coef = coef if logreg.classes_[1] == "AI" else -coef
    ai_coef_word = ai_coef[offset : offset + n_word]

    contributions = []
    unigram_scores = {}
    for col_idx, val in zip(row.indices, row.data):
        score = float(val * word_weight * ai_coef_word[col_idx])
        term = str(feature_names[col_idx])
        contributions.append((term, score))
        if " " not in term:
            unigram_scores[term] = score

    top_ai = sorted([c for c in contributions if c[1] > 0], key=lambda x: x[1], reverse=True)[:top_k]
    top_human = sorted([c for c in contributions if c[1] < 0], key=lambda x: x[1])[:top_k]

    max_abs = max((abs(v) for v in unigram_scores.values()), default=0.0)
    parts = re.split(r"(\w+)", text)
    html_parts = []
    for part in parts:
        if re.fullmatch(r"\w+", part):
            score = unigram_scores.get(part.lower(), 0.0)
            escaped = html.escape(part)
            if max_abs > 0 and abs(score) / max_abs >= 0.08:
                alpha = 0.14 + 0.42 * (abs(score) / max_abs)
                color = (
                    f"rgba(239, 68, 68, {alpha:.2f})"
                    if score > 0
                    else f"rgba(16, 185, 129, {alpha:.2f})"
                )
                direction = "AI" if score > 0 else "Human"
                html_parts.append(
                    f'<span title="{direction}: {score:+.4f}" '
                    f'style="background:{color}; padding:1px 3px; border-radius:4px;">{escaped}</span>'
                )
            else:
                html_parts.append(escaped)
        else:
            html_parts.append(html.escape(part))

    highlighted_html = (
        '<div style="line-height:1.85; padding:12px 14px; border:1px solid rgba(128,128,128,0.28); '
        'border-radius:8px; font-size:0.97rem;">'
        + "".join(html_parts)
        + "</div>"
    )
    return highlighted_html, top_ai, top_human


def render_detector(vectorizer, logreg, linear_svc, qwen_detector, use_qwen: bool):
    if "text_input" not in st.session_state:
        st.session_state.text_input = ""
    if "last_upload" not in st.session_state:
        st.session_state.last_upload = None

    st.subheader("Nhập văn bản cần kiểm tra")

    uploaded_file = st.file_uploader(
        "Tùy chọn: tải nội dung từ file .txt (UTF-8)",
        type=["txt"],
    )
    if uploaded_file is None:
        st.session_state.last_upload = None
    else:
        file_key = f"{uploaded_file.name}:{uploaded_file.size}"
        if st.session_state.last_upload != file_key:
            st.session_state.text_input = uploaded_file.getvalue().decode("utf-8", errors="ignore")
            st.session_state.last_upload = file_key

    btn_cols = st.columns(len(EXAMPLES) + 1)
    for idx, (label, sample_text) in enumerate(EXAMPLES.items()):
        with btn_cols[idx]:
            if st.button(label, use_container_width=True):
                st.session_state.text_input = sample_text
    with btn_cols[-1]:
        if st.button("Xóa nội dung", use_container_width=True):
            st.session_state.text_input = ""
            st.rerun()

    text_input = st.text_area(
        "Dán văn bản tiếng Việt hoặc tiếng Anh vào đây:",
        height=190,
        placeholder="Nhập hoặc dán văn bản...",
        key="text_input",
    )

    cleaned = preprocess_text(text_input) or ""
    if cleaned:
        word_count = len(cleaned.split())
        char_count = len(cleaned)
        sentence_count = len(split_sentences(cleaned))
        st.caption(f"Thống kê: {word_count} từ · {char_count} ký tự · {sentence_count} câu")
        if char_count < 100 or word_count < 30:
            st.info(
                "Văn bản hơi ngắn (dưới 100 ký tự hoặc 30 từ). Kết quả có thể kém ổn định; "
                "nên nhập ít nhất 1 đoạn văn (từ 30–50 từ trở lên)."
            )

    if st.button("Phân tích văn bản", type="primary"):
        if not cleaned:
            st.warning("Bạn hãy nhập văn bản trước.")
            return

        text_vector = vectorizer.transform([cleaned])

        # Logistic Regression
        pred_logreg = str(logreg.predict(text_vector)[0])
        probs = logreg.predict_proba(text_vector)[0]
        ai_index = list(logreg.classes_).index("AI")
        ai_prob = float(np.clip(probs[ai_index], 0.0, 1.0))
        ai_score = ai_prob * 100

        # LinearSVC (căn chiều để > 0 luôn nghiêng về AI, < 0 nghiêng về Human)
        pred_svc = str(linear_svc.predict(text_vector)[0])
        svc_score = float(linear_svc.decision_function(text_vector)[0])
        if linear_svc.classes_[1] != "AI":
            svc_score = -svc_score

        votes = [pred_logreg, pred_svc]
        qwen_result = None
        qwen_error = None

        if use_qwen:
            try:
                with st.spinner("Qwen 2.5 3B đang phân tích văn bản..."):
                    qwen_result = qwen_detector.predict(cleaned, include_reason=True)
                if qwen_result["label"] in {"AI", "Human"}:
                    votes.append(qwen_result["label"])
            except Exception as exc:
                qwen_error = str(exc)

        st.subheader("Kết quả dự đoán")

        ai_votes = votes.count("AI")
        human_votes = votes.count("Human")
        total_votes = len(votes)
        if ai_votes > human_votes:
            st.warning(f"Tổng hợp đồng thuận: {ai_votes}/{total_votes} mô hình đánh giá nghiêng về **AI**.")
        elif human_votes > ai_votes:
            st.success(f"Tổng hợp đồng thuận: {human_votes}/{total_votes} mô hình đánh giá nghiêng về **Human**.")
        else:
            st.info(f"Tổng hợp đồng thuận: Các mô hình đang chia đều ({ai_votes} AI / {human_votes} Human).")

        st.metric("Xác suất AI theo Logistic Regression", f"{ai_score:.2f}%")
        st.progress(ai_prob)

        col1, col2 = st.columns(2)
        with col1:
            with st.container(border=True):
                st.markdown("### Logistic Regression")
                if pred_logreg == "AI":
                    st.warning("Có dấu hiệu do AI tạo ra")
                else:
                    st.success("Được phân loại là Human")
                st.caption(f"Xác suất AI: {ai_score:.2f}%")

        with col2:
            with st.container(border=True):
                st.markdown("### LinearSVC")
                if pred_svc == "AI":
                    st.warning("Có dấu hiệu do AI tạo ra")
                else:
                    st.success("Được phân loại là Human")
                st.caption(f"Điểm biên quyết định: {svc_score:+.3f} (> 0: AI · < 0: Human)")

        if use_qwen:
            st.divider()
            st.subheader("Qwen 2.5 3B")
            if qwen_error:
                st.error(f"Không thể phân tích bằng Qwen: {qwen_error}")
                st.caption("Kiểm tra Ollama đang chạy và đã tải model: `ollama pull qwen2.5:3b`")
            elif qwen_result:
                if qwen_result["label"] == "AI":
                    st.warning("Qwen: Có dấu hiệu do AI tạo ra")
                else:
                    st.success("Qwen: Được phân loại là Human")
                st.write("**Lý do:**", qwen_result["reason"] or "(Không có giải thích)")

        st.divider()
        st.subheader("Giải thích đặc trưng từ Logistic Regression")
        highlighted_html, top_ai, top_human = explain_word_contributions(cleaned, vectorizer, logreg)
        st.markdown(highlighted_html, unsafe_allow_html=True)

        c_ai, c_hu = st.columns(2)
        with c_ai:
            st.write("**Top cụm từ (1–2 từ) kéo về AI:**")
            if top_ai:
                st.dataframe(
                    pd.DataFrame([{"Cụm từ": t, "Đóng góp": round(s, 4)} for t, s in top_ai]),
                    hide_index=True,
                    use_container_width=True,
                )
            else:
                st.caption("Không có cụm từ nổi bật kéo về AI.")
        with c_hu:
            st.write("**Top cụm từ (1–2 từ) kéo về Human:**")
            if top_human:
                st.dataframe(
                    pd.DataFrame([{"Cụm từ": t, "Đóng góp": round(s, 4)} for t, s in top_human]),
                    hide_index=True,
                    use_container_width=True,
                )
            else:
                st.caption("Không có cụm từ nổi bật kéo về Human.")

        with st.expander("Xem 5 chỉ số văn phong (StylometricFeatures)", expanded=True):
            feats = StylometricFeatures().transform([cleaned])[0]
            fcols = st.columns(5)
            fcols[0].metric("Độ dài từ TB", f"{feats[0]:.2f}")
            fcols[1].metric("Độ dài câu TB", f"{feats[1]:.1f}")
            fcols[2].metric("Độ lệch câu", f"{feats[2]:.1f}")
            fcols[3].metric("Đa dạng từ (TTR)", f"{feats[3]:.2f}")
            fcols[4].metric("Mật độ dấu phẩy", f"{feats[4]:.3f}")

        st.info(
            "Lưu ý phạm vi: Mô hình ML đạt độ chính xác rất cao trên văn bản học thuật "
            "(cả trong miền FAIDSet lẫn bộ thử nghiệm học thuật ngoài miền), nhưng có thể "
            "bỏ lọt văn bản AI đời thường (casual)."
        )


def main():
    st.set_page_config(
        page_title="AI Text Detector",
        page_icon="🔎",
        layout="wide",
    )

    with st.sidebar:
        st.header("Thông tin dự án")
        st.write("**Đề tài:** Nhận diện văn bản do AI tạo ra (AGTD)")
        st.write("**Ngôn ngữ:** Tiếng Việt và tiếng Anh")
        st.write("**Mô hình:** Logistic Regression, LinearSVC, Qwen 2.5 3B")
        st.divider()
        use_qwen = st.checkbox(
            "Chạy thêm Qwen 2.5 3B (cần bật Ollama)",
            value=True,
            help="Bỏ tích nếu muốn chấm nhanh bằng 2 mô hình ML hoặc khi máy demo chưa bật Ollama.",
        )
        st.divider()
        st.caption(
            "Công cụ phục vụ mục đích nghiên cứu và học tập. "
            "Kết quả dự đoán không phải bằng chứng tuyệt đối về tác giả."
        )

    st.title("AI-Generated Text Detector")
    st.write(
        "Hệ thống nhận diện văn bản tiếng Việt và tiếng Anh kết hợp mô hình học máy "
        "(Logistic Regression, LinearSVC) và LLM cục bộ (Qwen 2.5 3B)."
    )

    try:
        vectorizer, logreg, linear_svc = load_models()
        qwen_detector = load_qwen()
    except Exception as load_err:
        st.error(f"Không tải được mô hình: {load_err}")
        st.stop()

    render_detector(vectorizer, logreg, linear_svc, qwen_detector, use_qwen)


if __name__ == "__main__":
    main()