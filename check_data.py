import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
train_path = BASE_DIR / "data" / "processed" / "train.csv"

df = pd.read_csv(train_path)

print("=== 1. TỔNG SỐ DÒNG & PHÂN BỐ NHÃN (%) ===")
print(df["label"].value_counts())
print((df["label"].value_counts(normalize=True) * 100).round(2))

print("\n=== 2. ĐỘ DÀI TRUNG BÌNH (SỐ TỪ) THEO NHÃN ===")
df["word_count"] = df["text"].astype(str).apply(lambda x: len(x.split()))
print(df.groupby("label")["word_count"].describe()[["mean", "min", "50%", "max"]])

if "source" in df.columns:
    print("\n=== 3. PHÂN BỐ THEO NGUỒN DỮ LIỆU ===")
    print(pd.crosstab(df["source"], df["label"]))

print("\n=== 4. XEM THỬ 2 MẪU AI ĐẦU TIÊN ===")
for i, t in enumerate(df[df["label"] == "AI"]["text"].head(2), 1):
    print(f"[AI {i}]: {str(t)[:200]}...\n")