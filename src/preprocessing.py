
import pandas as pd


def preprocess_text(text):
    """
    Chuẩn hóa kiểu dữ liệu của một văn bản.
    Không thay đổi nội dung gốc.
    """

    if pd.isna(text):
        return None

    return str(text)


def preprocess_dataframe(
    df,
    text_col="text",
    label_col="label"
):
    """
    Tiền xử lý DataFrame:
    - Loại bỏ dòng thiếu text hoặc label.
    - Chuyển text và label thành chuỗi.
    """

    required_columns = {text_col, label_col}

    if not required_columns.issubset(df.columns):
        raise ValueError(
            f"DataFrame phải có các cột: {required_columns}"
        )

    df = df.dropna(
        subset=[text_col, label_col]
    ).copy()

    df[text_col] = df[text_col].astype(str)
    df[label_col] = df[label_col].astype(str)

    return df
