import pandas as pd
import requests
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"
OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:3b"

PROMPTS = [
    "Write a 3-sentence paragraph about how artificial intelligence helps students learn in modern education.",
    "Write a short paragraph (40 words) explaining the benefits of regular exercise and healthy eating.",
    "Write a brief 3-sentence overview of why renewable energy is important for the future.",
    "Explain in 3 sentences how social media affects daily communication among young people.",
    "Viết một đoạn văn ngắn khoảng 3 câu về vai trò của trí tuệ nhân tạo trong giáo dục hiện nay.",
    "Viết đoạn văn ngắn 40 từ nêu lợi ích của việc đọc sách mỗi ngày.",
    "Viết 3 câu giải thích tầm quan trọng của việc bảo vệ môi trường đô thị.",
    "Viết một đoạn văn ngắn về tác động của công nghệ số đối với công việc văn phòng."
]

HUMAN_SAMPLES = [
    "Hôm qua trời mưa to quá nên mình phải trú dưới mái hiên gần quán cà phê mất cả tiếng đồng hồ.",
    "Học nhóm ở thư viện giúp mình tập trung hơn hẳn so với ngồi ở phòng trọ một mình.",
    "Sáng nay đường kẹt cứng ngay ngã tư nên mình tới lớp muộn mất mười lăm phút.",
    "Cuối tuần này mình định về quê thăm ông bà vì cả tháng rồi bận ôn thi chưa về được.",
    "I tried cooking pho at home yesterday, and although the broth took hours, it tasted really good.",
    "My commute to university takes nearly forty minutes every morning because of heavy traffic near the bridge.",
    "Studying late at night never works for me, so I usually wake up early to review my notes.",
    "We spent the whole afternoon debugging the Python script before realizing it was just a typo."
]

def generate_text(prompt):
    res = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL_NAME,
            "prompt": prompt,
            "stream": False,
            "options": {"temperature": 0.8, "num_predict": 120}
        },
        timeout=180
    )
    res.raise_for_status()
    return res.json()["response"].strip()

def main():
        backup_path = DATA_DIR / "train_backup.csv"
        train_path = DATA_DIR / "train.csv"
        df = pd.read_csv(backup_path if backup_path.exists() else train_path)

        new_rows = []
        print("Đang dùng Qwen 2.5 3B sinh dữ liệu AI đa chủ đề...")
        for idx, p in enumerate(PROMPTS, 1):
            for j in range(1, 6):  # 8 chủ đề x 5 mẫu = 40 mẫu AI (nhanh và an toàn)
                try:
                    text = generate_text(p)
                    new_rows.append({"text": text, "label": "AI", "source": "qwen-general"})
                    print(f"Chủ đề {idx}/8 - Mẫu {j}/5 xong")
                except Exception as e:
                    print(f"Bỏ qua mẫu {j} chủ đề {idx} do timeout: {e}")

        # Bổ sung số mẫu Human tương ứng với số mẫu AI đã sinh được
        repeat_times = max(1, len(new_rows) // len(HUMAN_SAMPLES))
        for text in HUMAN_SAMPLES * repeat_times:
            new_rows.append({"text": text, "label": "Human", "source": "human-general"})

        df_new = pd.concat([df, pd.DataFrame(new_rows)], ignore_index=True)
        df_new.to_csv(train_path, index=False, encoding="utf-8")
        print(f"\nHoàn tất! Đã thêm {len(new_rows)} mẫu mới. Tổng số mẫu trong train.csv: {len(df_new)}")

if __name__ == "__main__":
    main()