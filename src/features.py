import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


class StylometricFeatures(BaseEstimator, TransformerMixin):
    """Trích xuất đặc trưng văn phong độc lập với chủ đề."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        feats = []
        for text in X:
            text = str(text)
            words = text.split()
            word_count = max(len(words), 1)
            sentences = [
                s.strip()
                for s in text.replace("!", ".").replace("?", ".").split(".")
                if s.strip()
            ]
            sent_lengths = [len(s.split()) for s in sentences] if sentences else [0]

            avg_word_len = sum(len(w) for w in words) / word_count
            avg_sent_len = float(np.mean(sent_lengths))
            std_sent_len = float(np.std(sent_lengths))
            ttr = len(set(w.lower() for w in words)) / word_count
            comma_rate = text.count(",") / word_count

            feats.append([avg_word_len, avg_sent_len, std_sent_len, ttr, comma_rate])
        return np.array(feats)