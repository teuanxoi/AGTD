from collections import defaultdict
from pathlib import Path
import random
import pandas as pd
from datasets import load_dataset

from src.preprocessing import preprocess_dataframe, preprocess_text

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"
TARGET_PER_LABEL = 1500
SEED = 42


def pick_round_robin(buckets: dict, limit: int):
    selected = []
    origin_counts = defaultdict(int)
    keys = sorted(buckets.keys())
    cursors = {k: 0 for k in keys}

    while len(selected) < limit:
        added_any = False
        for k in keys:
            idx = cursors[k]
            if idx < len(buckets[k]):
                selected.append(buckets[k][idx])
                cursors[k] += 1
                origin_counts[k] += 1
                added_any = True
                if len(selected) >= limit:
                    break
        if not added_any:
            break
    return selected, dict(origin_counts)


def main():
    backup_path = DATA_DIR / "train_backup.csv"
    train_path = DATA_DIR / "train.csv"

    df_base = pd.read_csv(backup_path if backup_path.exists() else train_path)
    if not backup_path.exists():
        df_base.to_csv(backup_path, index=False, encoding="utf-8-sig")

    raw_base_len = len(df_base)
    df_base = preprocess_dataframe(df_base, deduplicate=True)
    print(f"Train gốc (FAIDSet): {raw_base_len} -> sau khi lọc trùng nội bộ: {len(df_base)}")

    # Chặn trùng lặp với Train gốc, Validation và Test
    forbidden = set(df_base["text"])
    for split_name in ["validation", "test"]:
        split_path = DATA_DIR / f"{split_name}.csv"
        if split_path.exists():
            df_split = preprocess_dataframe(pd.read_csv(split_path))
            forbidden.update(df_split["text"])

    print("Đang tải dữ liệu HC3...")
    data_url = "https://huggingface.co/datasets/Hello-SimpleAI/HC3/resolve/main/all.jsonl"
    ds = load_dataset("json", data_files=data_url, split="train")

    human_buckets = defaultdict(list)
    ai_buckets = defaultdict(list)
    seen = set(forbidden)

    for row in ds:
        src = str(row.get("source") or "unknown")
        for h in row.get("human_answers") or []:
            text = preprocess_text(h)
            if text and 30 <= len(text.split()) <= 250 and text not in seen:
                human_buckets[src].append(text)
                seen.add(text)

        for a in row.get("chatgpt_answers") or []:
            text = preprocess_text(a)
            if text and 30 <= len(text.split()) <= 250 and text not in seen:
                ai_buckets[src].append(text)
                seen.add(text)

    rng = random.Random(SEED)
    for buckets in (human_buckets, ai_buckets):
        for k in buckets:
            rng.shuffle(buckets[k])

    human_texts, human_origins = pick_round_robin(human_buckets, TARGET_PER_LABEL)
    ai_texts, ai_origins = pick_round_robin(ai_buckets, TARGET_PER_LABEL)

    print(f"Đã chọn {len(ai_texts)} AI theo nguồn: {ai_origins}")
    print(f"Đã chọn {len(human_texts)} Human theo nguồn: {human_origins}")

    new_rows = (
        [{"text": t, "label": "AI", "source": "hc3-general"} for t in ai_texts]
        + [{"text": t, "label": "Human", "source": "hc3-general"} for t in human_texts]
    )

    df_final = pd.concat([df_base, pd.DataFrame(new_rows)], ignore_index=True)
    df_final.to_csv(train_path, index=False, encoding="utf-8-sig")

    print(f"\nHoàn tất! Tổng số mẫu train.csv: {len(df_final)}")
    print("Phân bố nhãn:", df_final["label"].value_counts().to_dict())
    print("Phân bố nguồn:", df_final["source"].value_counts().to_dict())


if __name__ == "__main__":
    main()