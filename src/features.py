import re
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

_ABBREV_RE = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|Jr|Sr|vs|etc|e\.g|i\.e|Fig|fig|Eq|Sec|Ref|No|Vol|pp|al|TP|ThS|TS|PGS|GS)\.",
    re.IGNORECASE,
)
_INITIAL_RE = re.compile(r"\b([A-ZÀ-Ỹ])\.")
_DECIMAL_RE = re.compile(r"(\d)\.(?=\d)")
_ELLIPSIS_RE = re.compile(r"\.{2,}")
_SENT_SPLIT_RE = re.compile(r"[.!?]+")
_SENT_PLACEHOLDER = "\u0000"


def split_sentences(text: str) -> list[str]:
    cleaned = _ELLIPSIS_RE.sub(" ", text)
    cleaned = _DECIMAL_RE.sub(rf"\1{_SENT_PLACEHOLDER}", cleaned)
    cleaned = _ABBREV_RE.sub(lambda m: m.group(0).replace(".", _SENT_PLACEHOLDER), cleaned)
    cleaned = _INITIAL_RE.sub(rf"\1{_SENT_PLACEHOLDER}", cleaned)
    return [s.strip() for s in _SENT_SPLIT_RE.split(cleaned) if s.strip()]


class StylometricFeatures(BaseEstimator, TransformerMixin):
    """Trích xuất 5 đặc trưng văn phong độc lập với chủ đề."""

    def fit(self, X, y=None):
        self.is_fitted_ = True
        return self

    def transform(self, X):
        feats = []
        for text in X:
            text = str(text).strip()
            words = text.split()
            word_count = max(len(words), 1)
            sentences = split_sentences(text)
            sent_lengths = [len(s.split()) for s in sentences] if sentences else [0]

            avg_word_len = sum(len(w) for w in words) / word_count
            avg_sent_len = float(np.mean(sent_lengths))
            std_sent_len = float(np.std(sent_lengths))
            ttr = len({w.lower() for w in words}) / word_count
            comma_rate = text.count(",") / word_count

            feats.append([avg_word_len, avg_sent_len, std_sent_len, ttr, comma_rate])
        return np.asarray(feats, dtype=float).reshape(-1, 5)


class ArrayClipper(BaseEstimator, TransformerMixin):
    """Giới hạn giá trị ngoại lai sau StandardScaler để tránh áp đảo TF-IDF."""

    def __init__(self, low: float = -5.0, high: float = 5.0):
        self.low = low
        self.high = high

    def fit(self, X, y=None):
        self.is_fitted_ = True
        return self

    def transform(self, X):
        return np.clip(X, self.low, self.high)