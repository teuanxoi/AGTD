# AGTD — AI-Generated Text Detection

Hệ thống nhận diện văn bản do AI tạo ra (hỗ trợ song ngữ Việt - Anh), kết hợp **Mô hình Học máy truyền thống (Logistic Regression, LinearSVC)** với **Mô hình Ngôn ngữ Lớn cục bộ (Qwen 2.5 3B qua Ollama)** trên giao diện web trực quan bằng **Streamlit**.

> **Lưu ý:** Dự án phục vụ mục đích nghiên cứu và học tập. Các dự đoán chỉ mang tính chất tham khảo, không phải bằng chứng khẳng định chắc chắn về tác giả của văn bản.

---

## 1. Cấu trúc thư mục dự án

```text
AGTD/
├── agents/                          # Cấu hình và tài liệu hỗ trợ quy trình phát triển
├── app/
│   └── app.py                       # Giao diện web Streamlit tích hợp 3 mô hình
├── data/
│   └── processed/                   # Dữ liệu train.csv, validation.csv, test.csv (ignored trên Git)
├── experiments/
│   └── qwen/                        # Tài liệu và thực nghiệm zero-shot/few-shot với Qwen
├── models/
│   └── tfidf_baseline/              # Lưu trữ tfidf_vectorizer.joblib, logreg.joblib, linear_svc.joblib
├── notebooks/
│   ├── 01_dataset_exploration.ipynb # Khám phá và phân tích đặc điểm tập dữ liệu gốc
│   ├── 02_dataset_preparation.ipynb # Tiền xử lý, loại bỏ trùng lặp và chia tập Train/Val/Test
│   └── 03_tfidf_logreg_svm.ipynb    # Thử nghiệm baseline TF-IDF với Logistic Regression & LinearSVC
├── outputs/
│   └── tfidf_baseline/              # Lưu kết quả đánh giá metrics.json
├── presentation/                    # Slide báo cáo tổng kết đề tài
├── prompts/                         # Mẫu prompt phục vụ đánh giá và suy luận LLM
├── report/                          # Báo cáo chi tiết bài tập lớn
├── results/                         # Tổng hợp bảng biểu và kết quả thực nghiệm
├── src/
│   ├── data_loader.py               # Đọc và kiểm tra định dạng dữ liệu CSV
│   ├── preprocessing.py             # Làm sạch và chuẩn hóa kiểu dữ liệu văn bản
│   ├── features.py                  # Trích xuất đặc trưng văn phong (StylometricFeatures)
│   ├── train_ml.py                  # Huấn luyện TF-IDF (Word + Char) + Style + ML models
│   ├── evaluate.py                  # Đánh giá độ chính xác (Accuracy, F1, ROC-AUC)
│   ├── inference.py                 # Module suy luận cho Logistic Regression & LinearSVC
│   ├── qwen_detector.py             # Module gọi API Ollama (Qwen 2.5 3B) kèm giải thích tiếng Việt
│   └── evaluate_qwen.py             # Đánh giá hiệu năng Qwen trên tập mẫu
├── fetch_general_data.py            # Script mở rộng dữ liệu đa chủ đề từ Hello-SimpleAI/HC3
├── LICENSE                          # Giấy phép mã nguồn dự án
└── requirements.txt                 # Danh sách thư viện Python cần thiết
```

---

## 2. Dữ liệu & Kỹ thuật Trích xuất Đặc trưng

### Nguồn dữ liệu
1. **Dữ liệu học thuật gốc (`FAIDSet`):** [ngocminhta/FAIDSet](https://huggingface.co/datasets/ngocminhta/FAIDSet) — bao gồm các nguồn văn bản AI (`gpt-text`, `gemini-text`, `deepseek-text` — nhãn `AI`) và văn bản do con người viết (`human-text` — nhãn `Human`). Toàn bộ dữ liệu trùng lặp giữa Train, Validation và Test đều được loại bỏ.
2. **Dữ liệu mở rộng đa chủ đề (`HC3`):** [Hello-SimpleAI/HC3](https://huggingface.co/datasets/Hello-SimpleAI/HC3) — bổ sung **3.000 mẫu** (1.500 AI + 1.500 Human) thuộc nhiều lĩnh vực đời thường (giáo dục, y tế, tài chính, công nghệ...) nhằm khắc phục hiện tượng lệch miền dữ liệu (*Domain Bias*) khi phân tích văn bản ngoài lĩnh vực nghiên cứu.

### Kiến trúc Đặc trưng (100.005 chiều)
Hệ thống kết hợp 3 nhóm đặc trưng thông qua `FeatureUnion`:
- **Word TF-IDF (`ngram_range=(1, 2)`, 50.000 chiều):** Bắt các từ khóa và cụm từ đặc trưng của AI.
- **Character TF-IDF (`char_wb`, `ngram_range=(3, 5)`, 50.000 chiều):** Nhận diện hình thái từ, cấu trúc hậu tố và thói quen sử dụng dấu câu độc lập với chủ đề.
- **Stylometric Features (5 chiều, chuẩn hóa bằng `StandardScaler`):** Độ dài từ trung bình, độ dài câu trung bình, độ lệch chuẩn độ dài câu, độ đa dạng từ vựng (TTR) và mật độ dấu phẩy.

---

## 3. Cài đặt môi trường

### Bước 1: Clone repository
```bash
git clone https://github.com/teuanxoi/AGTD.git
cd AGTD
```

### Bước 2: Tạo và kích hoạt môi trường ảo
```bash
python -m venv .venv
```
- **Trên Windows (PowerShell / CMD):**
  ```bash
  .venv\Scripts\activate
  ```
- **Trên Linux / macOS:**
  ```bash
  source .venv/bin/activate
  ```

### Bước 3: Cài đặt thư viện Python
```bash
pip install -r requirements.txt
```

### Bước 4: Cài đặt Ollama và tải mô hình Qwen 2.5 3B
1. Tải và cài đặt **Ollama** từ [https://ollama.com](https://ollama.com).
2. Mở Terminal và tải mô hình `qwen2.5:3b` về máy:
   ```bash
   ollama pull qwen2.5:3b
   ```
   *(Đảm bảo dịch vụ Ollama đang chạy tại `http://localhost:11434` trước khi sử dụng chức năng phân tích bằng Qwen).*

---

## 4. Quy trình chuẩn bị dữ liệu, Huấn luyện & Đánh giá

*(Lưu ý: Nếu trong thư mục `models/tfidf_baseline/` đã có sẵn các file `.joblib`, bạn có thể chuyển thẳng sang **Bước 5** để chạy ứng dụng web).*

### Bước 1: Tạo dữ liệu xử lý
1. Mở notebook `notebooks/02_dataset_preparation.ipynb` và chạy lần lượt tất cả các cell từ đầu đến cuối để tạo các file:
   - `data/processed/train.csv`
   - `data/processed/validation.csv`
   - `data/processed/test.csv`
2. *(Khuyên dùng)* Chạy script bổ sung 3.000 mẫu đa chủ đề từ `HC3` vào tập `train.csv`:
   ```bash
   python fetch_general_data.py
   ```

### Bước 2: Huấn luyện mô hình Học máy
Chạy lệnh sau để trích xuất đặc trưng và lưu các mô hình vào `models/tfidf_baseline/`:
```bash
python -m src.train_ml
```
Các file được tạo ra gồm: `tfidf_vectorizer.joblib`, `logreg.joblib`, `linear_svc.joblib`.

### Bước 3: Đánh giá hiệu năng
- **Đánh giá Logistic Regression & LinearSVC trên tập Validation và Test:**
  ```bash
  python -m src.evaluate
  ```
  Kết quả chi tiết được xuất ra file `outputs/tfidf_baseline/metrics.json`.
- **Đánh giá thử nghiệm Qwen 2.5 3B (Zero-shot / Few-shot):**
  ```bash
  python -m src.evaluate_qwen
  ```
  Xem thêm chi tiết tại: [Hướng dẫn và kết quả Qwen](experiments/qwen/README.md).

---

## 5. Chạy ứng dụng Web (Streamlit)

Khởi động giao diện bằng lệnh:

```bash
streamlit run app/app.py
```

Truy cập địa chỉ hiển thị trên Terminal (mặc định là `http://localhost:8501`) để nhập văn bản tiếng Việt hoặc tiếng Anh và xem kết quả phân tích song song từ cả 3 mô hình.

---

## 6. Kết quả thực nghiệm (Tập Test)

| Mô hình | Đặc trưng sử dụng | Accuracy | F1-Score (Macro) | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: |
| **Logistic Regression** (Baseline) | Word TF-IDF (1-2 gram) | 96.13% | 0.9587 | 0.9955 |
| **LinearSVC** (Baseline) | Word TF-IDF (1-2 gram) | 96.61% | 0.9641 | 0.9964 |
| **Logistic Regression** (Cải tiến) | Word + Char TF-IDF + Stylometric | 98.53% | 0.9846 | 0.9995 |
| **LinearSVC** (Cải tiến) | Word + Char TF-IDF + Stylometric | **98.99%** | **0.9895** | **0.9995** |