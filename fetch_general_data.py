import pandas as pd
from pathlib import Path
from datasets import load_dataset

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"


def main():
    backup_path = DATA_DIR / "train_backup.csv"
    train_path = DATA_DIR / "train.csv"

    df_base = pd.read_csv(backup_path if backup_path.exists() else train_path)
    if not backup_path.exists():
        df_base.to_csv(backup_path, index=False, encoding="utf-8")

    print("Đang tải dữ liệu đa chủ đề trực tiếp từ file JSONL của HC3...")
    data_url = "https://huggingface.co/datasets/Hello-SimpleAI/HC3/resolve/main/all.jsonl"
    ds = load_dataset("json", data_files=data_url, split="train")

    human_texts = []
    ai_texts = []

    for row in ds:
        for h in row.get("human_answers", []):
            h_clean = str(h).strip()
            if 30 <= len(h_clean.split()) <= 250 and len(human_texts) < 1500:
                human_texts.append(h_clean)

        for a in row.get("chatgpt_answers", []):
            a_clean = str(a).strip()
            if 30 <= len(a_clean.split()) <= 250 and len(ai_texts) < 1500:
                ai_texts.append(a_clean)

        if len(human_texts) >= 1500 and len(ai_texts) >= 1500:
            break

    print(f"Đã trích xuất {len(ai_texts)} mẫu AI và {len(human_texts)} mẫu Human đa chủ đề.")

    new_rows = (
        [{"text": t, "label": "AI", "source": "hc3-general"} for t in ai_texts]
        + [{"text": t, "label": "Human", "source": "hc3-general"} for t in human_texts]
    )

    df_final = pd.concat([df_base, pd.DataFrame(new_rows)], ignore_index=True)
    df_final.to_csv(train_path, index=False, encoding="utf-8")

    print(f"\nHoàn tất! Tổng số mẫu trong train.csv hiện tại: {len(df_final)}")
    print("Phân bố nhãn mới:\n", df_final["label"].value_counts())


if __name__ == "__main__":
    main()