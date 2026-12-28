# AGTD — AI-Generated Text Detection

Hệ thống nhận diện văn bản do AI tạo ra (hỗ trợ song ngữ Việt - Anh), kết hợp **Mô hình Học máy truyền thống (Logistic Regression, LinearSVC)** với **Qwen 2.5 3B (Zero-shot qua Ollama)** theo cơ chế biểu quyết đồng thuận 3 mô hình trên giao diện web 1 trang bằng **Streamlit**.

> **Lưu ý:** Dự án phục vụ mục đích nghiên cứu và học tập. Các dự đoán chỉ mang tính chất tham khảo, không phải bằng chứng khẳng định chắc chắn về tác giả của văn bản.

---

## 1. Cấu trúc thư mục dự án

```text
AGTD/
├── agents/                              # Cấu hình và tài liệu hỗ trợ quy trình phát triển
├── app/
│   └── app.py                           # Giao diện web Streamlit 1 trang biểu quyết 3 mô hình
├── data/
│   └── processed/                       # train.csv, validation.csv, test.csv (ignored trên Git)
├── experiments/
│   └── qwen/                            # Tài liệu và thực nghiệm zero-shot/few-shot với Qwen
├── models/
│   └── tfidf_baseline/                  # tfidf_vectorizer.joblib, logreg.joblib, linear_svc.joblib, model_meta.json
├── notebooks/
│   ├── 01_dataset_exploration.ipynb     # Khám phá và phân tích đặc điểm tập dữ liệu gốc
│   ├── 02_dataset_preparation.ipynb     # Tiền xử lý, loại bỏ trùng lặp và chia tập Train/Val/Test
│   └── 03_tfidf_logreg_svm.ipynb        # Thử nghiệm baseline TF-IDF với Logistic Regression & LinearSVC
├── outputs/
│   ├── ablation/
│   │   └── ablation_results.json        # Kết quả thực nghiệm ablation (C1–C6)
│   ├── manual_eval/
│   │   ├── manual_metrics.json          # Kết quả đánh giá trên 24 mẫu ngoài miền (OOD)
│   │   └── manual_predictions.csv       # Dự đoán chi tiết từng mẫu OOD
│   ├── qwen/
│   │   ├── metrics_qwen3b.json          # Kết quả Qwen 2.5 3B trên 100 mẫu FAIDSet Test
│   │   └── predictions_qwen3b_test.jsonl
│   └── tfidf_baseline/
│       └── metrics.json                 # Kết quả chi tiết LogReg & LinearSVC (Val/Test)
├── presentation/                        # Slide báo cáo tổng kết đề tài
├── prompts/                             # Mẫu prompt phục vụ đánh giá và suy luận LLM
├── report/                              # Báo cáo chi tiết bài tập lớn
├── results/
│   ├── figures/                         # 8 biểu đồ (Confusion Matrix, ROC, Ablation, OOD)
│   └── manual_test_cases.csv            # Bộ 24 mẫu kiểm thử ngoài miền (Việt/Anh × Học thuật/Đời thường)
├── src/
│   ├── data_loader.py                   # Đọc và kiểm tra định dạng dữ liệu CSV
│   ├── preprocessing.py                 # Làm sạch và chuẩn hóa kiểu dữ liệu văn bản
│   ├── features.py                      # Trích xuất đặc trưng văn phong (StylometricFeatures)
│   ├── train_ml.py                      # Huấn luyện TF-IDF (Word + Char) + Style + ML models
│   ├── evaluate.py                      # Đánh giá Accuracy, F1, ROC-AUC và vẽ Confusion Matrix/ROC
│   ├── inference.py                     # Module suy luận cho Logistic Regression & LinearSVC
│   ├── qwen_detector.py                 # Module gọi API Ollama (Qwen 2.5 3B) kèm giải thích tiếng Việt
│   ├── evaluate_qwen.py                 # Đánh giá hiệu năng Qwen trên tập mẫu cân bằng
│   ├── eval_manual.py                   # Đánh giá 3 mô hình trên bộ mẫu ngoài miền (OOD)
│   └── run_ablation.py                  # Chạy thực nghiệm so sánh cấu hình đặc trưng & HC3 (C1–C6)
├── fetch_general_data.py                # Script thử nghiệm bổ sung dữ liệu HC3 (không dùng cho mô hình chốt)
├── LICENSE                              # Giấy phép mã nguồn dự án
└── requirements.txt                     # Danh sách thư viện Python cần thiết
```

---

## 2. Dữ liệu & Kỹ thuật Trích xuất Đặc trưng

### Nguồn dữ liệu chính (`NO_HC3`)
Mô hình học máy chốt sử dụng hoàn toàn dữ liệu học thuật từ **`FAIDSet`**: [ngocminhta/FAIDSet](https://huggingface.co/datasets/ngocminhta/FAIDSet) (`use_hc3 = false`, `effective_hc3_share = 0.0`). Thực nghiệm ablation cho thấy việc trộn thêm dữ liệu đa chủ đề **`HC3`** (`C4–C6`) làm giảm hiệu năng trên tập kiểm thử `FAIDSet` so với cấu hình chỉ dùng `FAIDSet`, do đó `fetch_general_data.py` chỉ được giữ lại cho mục đích tái lập thực nghiệm.

Phân bố dữ liệu sau tiền xử lý và lọc trùng lặp:
- **Train (`25.540` mẫu):** `human-text`: 14.150 (`Human`) | `gpt-text`: 5.352, `gemini-text`: 3.019, `deepseek-text`: 3.019 (`AI`: 11.390).
- **Validation (`4.965` mẫu):** `human-text`: 3.024 (`Human`) | `gpt-text`: 647, `gemini-text`: 647, `deepseek-text`: 647 (`AI`: 1.941).
- **Test (`4.963` mẫu):** `human-text`: 3.022 (`Human`) | `gpt-text`: 647, `gemini-text`: 647, `deepseek-text`: 647 (`AI`: 1.941).

### Kiến trúc Đặc trưng (`100.005` chiều)
Hệ thống kết hợp 3 nhóm đặc trưng thông qua `FeatureUnion` (`style_weight = 1.0` ở mô hình chốt):
- **Word TF-IDF (`ngram_range=(1, 2)`, 50.000 chiều):** Bắt các từ khóa và cụm từ đặc trưng của AI.
- **Character TF-IDF (`char_wb`, `ngram_range=(3, 5)`, 50.000 chiều):** Nhận diện hình thái từ, cấu trúc hậu tố và thói quen sử dụng dấu câu độc lập với chủ đề.
- **Stylometric Features (5 chiều, chuẩn hóa bằng `StandardScaler`):** Độ dài từ trung bình, độ dài câu trung bình, độ lệch chuẩn độ dài câu, độ đa dạng từ vựng (TTR) và mật độ dấu phẩy.

---

## 3. Cài đặt môi trường

### Bước 1: Clone repository
```bash
git clone [https://github.com/teuanxoi/AGTD.git](https://github.com/teuanxoi/AGTD.git)
cd AGTD
```

### Bước 2: Tạo và kích hoạt môi trường ảo
```bash
python -m venv .venv
```
- **Trên Windows (PowerShell):**
  ```powershell
  .venv\Scripts\Activate.ps1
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
2. Tải mô hình `qwen2.5:3b` về máy:
   ```bash
   ollama pull qwen2.5:3b
   ```
   *(Đảm bảo dịch vụ Ollama đang chạy tại `http://localhost:11434` trước khi bật phân tích bằng Qwen).*

---

## 4. Quy trình chuẩn bị dữ liệu, Huấn luyện & Đánh giá

*(Lưu ý: Nếu thư mục `models/tfidf_baseline/` đã có sẵn các file `.joblib`, bạn có thể chuyển thẳng sang **Bước 5** để chạy ứng dụng web).*

### Bước 1: Chuẩn bị dữ liệu `FAIDSet`
Đặt các file dữ liệu đã xử lý từ **`FAIDSet`** vào thư mục `data/processed/` (hoặc mở và chạy toàn bộ notebook `notebooks/02_dataset_preparation.ipynb`) để tạo:
- `data/processed/train.csv`
- `data/processed/validation.csv`
- `data/processed/test.csv`

*(Không chạy `fetch_general_data.py` nếu muốn tái lập đúng mô hình chốt `NO_HC3`).*

### Bước 2: Huấn luyện mô hình Học máy
```bash
python -m src.train_ml
```
Các file được lưu vào `models/tfidf_baseline/`: `tfidf_vectorizer.joblib`, `logreg.joblib`, `linear_svc.joblib`, `model_meta.json`.

### Bước 3: Đánh giá hiệu năng
- **Đánh giá Logistic Regression & LinearSVC (Validation và Test):**
  ```bash
  python -m src.evaluate
  ```
  Xuất kết quả ra `outputs/tfidf_baseline/metrics.json` cùng các biểu đồ Confusion Matrix và ROC trong `results/figures/`.
- **Chạy thực nghiệm ablation (C1–C6):**
  ```bash
  python -m src.run_ablation
  ```
  Xuất kết quả ra `outputs/ablation/ablation_results.json` và `results/figures/ablation_test_f1.png`.
- **Đánh giá Qwen 2.5 3B trên 100 mẫu cân bằng của tập Test:**
  ```bash
  python -m src.evaluate_qwen
  ```
  Xuất kết quả ra `outputs/qwen/metrics_qwen3b.json` và `outputs/qwen/predictions_qwen3b_test.jsonl`. Xem thêm tại: [experiments/qwen/README.md](experiments/qwen/README.md).
- **Đánh giá ngoài miền trên `results/manual_test_cases.csv`:**
  ```bash
  python -m src.eval_manual
  ```
  Xuất kết quả ra `outputs/manual_eval/` và `results/figures/ood_comparison.png`.

---

## 5. Chạy ứng dụng Web (Streamlit)

Khởi động giao diện web 1 trang (`AI-Generated Text Detector`) bằng lệnh:

```bash
streamlit run app/app.py
```

Truy cập `http://localhost:8501` để sử dụng các tính năng:
- Dán trực tiếp văn bản tiếng Việt/Anh, tải file `.txt` (UTF-8) hoặc chọn nhanh 2 nút mẫu (**Ví dụ học thuật**, **Ví dụ đời thường**).
- Xem kết quả **biểu quyết đồng thuận 3 mô hình ngang hàng** (`Logistic Regression`, `LinearSVC`, `Qwen 2.5 3B`) — tùy chọn bật/tắt `Qwen 2.5 3B` ở thanh bên trái.
- Xem giải thích đóng góp từ khóa (highlight đỏ/xanh từ `word_tfidf` của `Logistic Regression`), bảng top cụm từ 1–2 gram, 5 chỉ số văn phong (`StylometricFeatures`) và lý do giải thích tiếng Việt từ `Qwen 2.5 3B`.

---

## 6. Kết quả thực nghiệm

### 6.1. Mô hình chốt (`NO_HC3`, `feature_dim = 100.005`, `style_weight = 1.0`)

| Tập | Mô hình | Accuracy | Macro-F1 | Weighted-F1 | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Validation (`4.965`) | **Logistic Regression** | 98.31% | 0.9823 | 0.9831 | 0.9994 |
| Validation (`4.965`) | **LinearSVC** | 98.67% | 0.9861 | 0.9867 | 0.9996 |
| Test (`4.963`) | **Logistic Regression** | 98.57% | 0.9850 | 0.9857 | 0.9995 |
| Test (`4.963`) | **LinearSVC** | **99.01%** | **0.9897** | **0.9901** | **0.9995** |

Độ chính xác theo từng nguồn trên tập Test (`4.963` mẫu):

| Nguồn | Số mẫu | Logistic Regression | LinearSVC |
| :--- | :---: | :---: | :---: |
| `gpt-text` | 647 | 99.85% (646/647) | **100.00% (647/647)** |
| `deepseek-text` | 647 | 99.38% (643/647) | **99.69% (645/647)** |
| `gemini-text` | 647 | 98.76% (639/647) | **99.38% (643/647)** |
| `human-text` | 3.022 | 98.08% (2.964/3.022) | **98.58% (2.979/3.022)** |

### 6.2. Thực nghiệm Qwen 2.5 3B Zero-shot (100 mẫu cân bằng `FAIDSet` Test)

| Mô hình | Mẫu | Invalid | Accuracy | Macro-F1 | F1 (AI) | F1 (Human) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **qwen2.5:3b** | 100 | 0 | 41.00% | 0.3924 | 0.4957 | 0.2892 |

Theo nguồn: `deepseek-text` 11/17 (`64.71%`), `gemini-text` 10/17 (`58.82%`), `gpt-text` 8/16 (`50.00%`), `human-text` 12/50 (`24.00%`). Ma trận nhầm lẫn: `AI→AI` 29, `AI→Human` 21, `Human→Human` 12, `Human→AI` 38.

### 6.3. Thực nghiệm Ablation trên tập Test (`4.963` mẫu)

*(Ghi chú: cấu hình `C3–C6` dùng `style_weight = 0.3`; mô hình chính ở mục 6.1 dùng `style_weight = 1.0`).*

| Cấu hình | Chiều đặc trưng | Train | LogReg Acc / Macro-F1 | LinearSVC Acc / Macro-F1 |
| :--- | :---: | :---: | :---: | :---: |
| `C1_word` | 50.000 | 25.540 | 98.61% / 0.9855 | 98.83% / 0.9878 |
| `C2_word_char` | 100.000 | 25.540 | 98.71% / 0.9865 | 98.99% / 0.9895 |
| `C3_word_char_style` | 100.005 | 25.540 | 98.59% / 0.9853 | **99.03% / 0.9899** |
| `C4_hc3_w1` (`hc3_w=1.0`) | 100.005 | 28.540 | 98.19% / 0.9811 | 98.55% / 0.9848 |
| `C5_hc3_w2` (`hc3_w=2.0`) | 100.005 | 28.540 | 97.99% / 0.9790 | 98.59% / 0.9853 |
| `C6_hc3_w4` (`hc3_w=4.0`) | 100.005 | 28.540 | 97.82% / 0.9773 | 98.55% / 0.9848 |

### 6.4. Kiểm thử ngoài miền (`results/manual_test_cases.csv`, 24 mẫu, 0 lỗi)

| Nhóm | Logistic Regression | LinearSVC | Qwen 2.5 3B |
| :--- | :---: | :---: | :---: |
| **Tổng thể (24)** | 16/24 (66.67%, F1 0.6250) | **17/24 (70.83%, F1 0.6812)** | 11/24 (45.83%, F1 0.4338) |
| Học thuật (12) | 10/12 (83.33%, F1 0.8286) | **11/12 (91.67%, F1 0.9161)** | 5/12 (41.67%, F1 0.4126) |
| Đời thường (12) | 6/12 (50.00%, F1 0.3333) | 6/12 (50.00%, F1 0.3333) | 6/12 (50.00%, F1 0.4375) |
| Tiếng Anh (12) | 8/12 (66.67%, F1 0.6250) | **9/12 (75.00%, F1 0.7333)** | 4/12 (33.33%, F1 0.3333) |
| Tiếng Việt (12) | 8/12 (66.67%, F1 0.6250) | 8/12 (66.67%, F1 0.6250) | 7/12 (58.33%, F1 0.4958) |

Chi tiết 4 nhóm con (6 mẫu/nhóm): `en_academic` (LogReg 5/6, LinearSVC **6/6**, Qwen 1/6), `vi_academic` (LogReg 5/6, LinearSVC 5/6, Qwen 4/6), `en_casual` (3/6 cả 3 mô hình), `vi_casual` (3/6 cả 3 mô hình).