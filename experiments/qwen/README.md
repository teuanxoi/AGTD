# Qwen qua Ollama trên FAIDSet

Thí nghiệm phân loại văn bản học thuật tiếng Việt và tiếng Anh theo cùng phạm vi nhị phân với notebook chuẩn bị dữ liệu của nhóm. `Human` lấy từ `human-text` và `AI` lấy từ `gpt-text`. Kết quả áp dụng cho hai nhóm này. FAIDSet còn có các nhóm văn bản có sự hỗ trợ của AI và văn bản do các họ mô hình khác tạo.

Nguồn dữ liệu [FAIDSet](https://huggingface.co/datasets/ngocminhta/FAIDSet). Mô hình mặc định [Qwen2.5 1.5B](https://ollama.com/library/qwen2.5:1.5b), bản lượng tử hóa Q4_K_M khoảng 986 MB.

## Chạy trên Windows

Cần Node.js 22 trở lên và [Ollama cho Windows](https://docs.ollama.com/windows). Mở ứng dụng Ollama, rồi chạy từ thư mục gốc của repo. Script dùng thư viện chuẩn của Node.js.

```powershell
ollama pull qwen2.5:1.5b
node experiments/qwen/run.mjs --per-label 3
node experiments/qwen/run.mjs --per-label 50
```

Lệnh đầu tải mô hình. Lệnh thứ hai chạy nhanh trên 6 văn bản, mỗi văn bản đi qua cả hai chế độ. Lệnh thứ ba chạy benchmark mặc định trên 100 văn bản với tổng cộng 200 lượt phân loại. Script tải ba split JSONL từ các thư mục gốc trong FAIDSet theo revision cố định.

Script tải tuần tự và giữ các tệp đã tải trong `.cache/faidset/` để dùng lại cho lần chạy tiếp theo. Khi Hugging Face trả HTTP 429, script chờ theo header phản hồi rồi thử lại một lần. Nếu vẫn gặp 429, có thể đặt token đọc Hugging Face cho cửa sổ PowerShell hiện tại rồi chạy lại.

```powershell
$env:HF_TOKEN = [System.Net.NetworkCredential]::new('', (Read-Host 'Hugging Face token' -AsSecureString)).Password
node experiments/qwen/run.mjs --per-label 3
```

Nếu đã tạo bộ CSV bằng notebook của nhóm, dùng cả ba tệp `train.csv`, `validation.csv`, `test.csv` có cột `text` và `label`.

```powershell
node experiments/qwen/run.mjs --data-dir data/processed --per-label 50
```

Kết quả mặc định nằm trong thư mục thời gian UTC bên dưới `experiments/qwen/results/`. Dùng `--out` với một đường dẫn mới để đặt tên cho lần chạy. Dùng `--help` để xem các tham số.

## Thiết kế prompt và đánh giá

| Thành phần | Zero-shot | Few-shot |
|---|---|---|
| Vai trò và tiêu chí phân loại | [system.txt](prompts/system.txt) | [system.txt](prompts/system.txt) |
| Ví dụ có nhãn | 0 | 4 ví dụ Train, gồm 2 Human và 2 AI |
| Lời nhắc cho văn bản cần phân loại | [zero-shot.txt](prompts/zero-shot.txt) | [few-shot.txt](prompts/few-shot.txt) |
| Đầu ra Ollama | `{"label":"Human"}` hoặc `{"label":"AI"}` | Cùng schema |

- Lấy cùng một tập Test cân bằng theo nhãn cho hai chế độ, với seed 42. Script chuẩn hóa Unicode và khoảng trắng, loại bản sao trùng văn bản và loại khỏi Test mọi văn bản trùng với Train hoặc Validation. Mỗi lượt phân loại dùng một lịch sử hội thoại riêng.
- Giữ nguyên model, seed, nhiệt độ 0, context 8.192 token và mức sinh tối đa 48 token. Văn bản vượt 2.400 byte UTF-8 được lấy phần đầu và cuối. Mỗi ví dụ few-shot có giới hạn 600 byte. Thứ tự hai chế độ được đảo ở nửa sau của tập Test để giảm ảnh hưởng từ thứ tự gọi mô hình lên thời gian phản hồi.
- Báo cáo Accuracy, Macro-F1, F1 từng lớp và số lượng theo cặp nhãn thật/dự đoán. Một phản hồi lỗi hoặc sai định dạng được thử lại một lần. Nếu vẫn lỗi, nó tính là dự đoán sai trong Accuracy và là false negative cho nhãn thật khi tính F1. Chỉ điền điểm cho chế độ đã thử đủ số mẫu và có ít nhất một phản hồi hợp lệ. Độ trễ đo ở phía script, gồm thời gian tải model nếu có và thời gian thử lại nếu có.
- Mẫu cân bằng theo nhãn và trộn hai ngôn ngữ. Điểm mô tả tập mẫu này. Dự đoán dựa trên văn phong có thể nhầm văn bản do người viết với văn bản do AI tạo.

## Bảng kết quả

Qwen2.5 1.5B chạy qua Ollama 0.18.3 trên cùng 100 văn bản Test ở cả hai chế độ, gồm 50 mẫu `Human` và 50 mẫu `AI`. Cả 200 lượt suy luận đều có phản hồi hợp lệ.

| Chế độ | Dự đoán đúng | Accuracy | Macro-F1 | F1 Human | F1 AI |
|---|---:|---:|---:|---:|---:|
| Zero-shot | 51/100 | 51% | 0,4650 | 0,3099 | 0,6202 |
| Few-shot | 60/100 | 60% | 0,5544 | 0,4118 | 0,6970 |

Few-shot tăng Accuracy 9 điểm phần trăm và Macro-F1 khoảng 0,0894 trên tập mẫu này. Few-shot vẫn gắn nhãn `AI` nhầm cho 36/50 văn bản `Human`.

[Bảng CSV benchmark](results/2026-12-08T03-35-43-842Z/summary.csv) · [Dự đoán từng mẫu](results/2026-12-08T03-35-43-842Z/predictions.jsonl) · [Cấu hình lần chạy](results/2026-12-08T03-35-43-842Z/run.json)

| Tệp được xuất | Nội dung |
|---|---|
| `summary.csv` | Hai dòng so sánh, điểm, độ trễ, số phản hồi hợp lệ và ma trận nhầm lẫn |
| `predictions.jsonl` | Mã mẫu SHA-256, chế độ, nhãn thật, nhãn dự đoán, độ trễ và phản hồi thô theo từng lượt |
| `few-shot-examples.json` | Văn bản thực tế và nhãn của 4 ví dụ từ Train đưa vào prompt |
| `run.json` | Tham số, phiên bản Ollama, digest của model, dấu vân tay dữ liệu và prompt, mã các mẫu Test cùng trạng thái lần chạy |
