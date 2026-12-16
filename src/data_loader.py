
from pathlib import Path
import pandas as pd


# Xác định thư mục gốc của dự án
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"


def load_dataset(split="train"):
    """
    Đọc một tập dữ liệu train, validation hoặc test.
    """

    valid_splits = ["train", "validation", "test"]

    if split not in valid_splits:
        raise ValueError(
            f"Split không hợp lệ: {split}. "
            f"Hãy chọn một trong {valid_splits}"
        )

    file_path = DATA_DIR / f"{split}.csv"

    if not file_path.exists():
        raise FileNotFoundError(
            f"Không tìm thấy file dữ liệu: {file_path}"
        )

    df = pd.read_csv(file_path)

    required_columns = {"text", "label"}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            "Dataset phải có hai cột: text và label"
        )

    df = df.dropna(subset=["text", "label"]).copy()

    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(str)

    return df


def load_all_datasets():
    """
    Đọc đồng thời cả ba tập dữ liệu.
    """

    return {
        "train": load_dataset("train"),
        "validation": load_dataset("validation"),
        "test": load_dataset("test")
    }
