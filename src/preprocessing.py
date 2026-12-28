import re
import unicodedata
import pandas as pd

_WHITESPACE_RE = re.compile(r"\s+")


def preprocess_text(text):
    """Chuẩn hóa Unicode NFC và gom khoảng trắng thừa."""
    if text is None or (not isinstance(text, str) and pd.isna(text)):
        return None
    normalized = unicodedata.normalize("NFC", str(text))
    return _WHITESPACE_RE.sub(" ", normalized).strip()


def preprocess_dataframe(
    df,
    text_col="text",
    label_col="label",
    deduplicate=False,
):
    required_columns = {text_col, label_col}
    if not required_columns.issubset(df.columns):
        raise ValueError(f"DataFrame phải có các cột: {required_columns}")

    out = df.dropna(subset=[text_col, label_col]).copy()
    out[text_col] = out[text_col].map(preprocess_text)
    out[label_col] = out[label_col].astype(str).str.strip()
    out = out[out[text_col].notna()].copy()
    out = out[out[text_col] != ""].copy()

    if deduplicate:
        label_nunique = out.groupby(text_col)[label_col].nunique()
        conflicting = set(label_nunique[label_nunique > 1].index)
        if conflicting:
            out = out[~out[text_col].isin(conflicting)].copy()
        out = out.drop_duplicates(subset=[text_col], keep="first").copy()

    return out.reset_index(drop=True)