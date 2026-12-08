# AGTD
A bilingual Vietnamese-English AI-generated text detection project using machine learning and LLMs.

Baseline Qwen qua Ollama và so sánh zero-shot/few-shot: [hướng dẫn và kết quả](experiments/qwen/README.md).
# Processed Dataset

Các file CSV trong thư mục `processed/` được tạo từ dataset FAIDSet.

## Cách tạo dữ liệu

1. Cài các thư viện trong `requirements.txt`.
2. Mở notebook `notebooks/02_dataset_preparation.ipynb`.
3. Chạy lần lượt tất cả các cell từ đầu đến cuối.
4. Notebook sẽ tạo các file:
   - `data/processed/train.csv`
   - `data/processed/validation.csv`
   - `data/processed/test.csv`

## Nguồn dữ liệu

FAIDSet: https://huggingface.co/datasets/ngocminhta/FAIDSet

Thực nghiệm baseline hiện sử dụng hai nhóm dữ liệu:
- `gpt-text` — nhãn AI
- `human-text` — nhãn Human

Notebook kiểm tra và loại các văn bản trùng giữa Train, Validation và Test.
