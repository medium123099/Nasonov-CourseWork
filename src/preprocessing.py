from __future__ import annotations

import re
from typing import Iterable, Tuple

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
PHONE_PATTERN = re.compile(r"\b(?:\+?\d[\d\-\s]{6,}\d)\b")
CUE_PATTERN = re.compile(
    r"[£$€]|(?:free|win|winner|prize|cash|claim|urgent|call|txt|text|sms)",
    re.IGNORECASE,
)
NON_ALNUM_PATTERN = re.compile(r"[^a-zA-Zа-яА-Я0-9\s]")
WHITESPACE_PATTERN = re.compile(r"\s+")


def clean_text(text: str) -> str:
    text = text.lower()
    text = URL_PATTERN.sub(" urltoken ", text)
    text = PHONE_PATTERN.sub(" phonetoken ", text)
    text = NON_ALNUM_PATTERN.sub(" ", text)
    return WHITESPACE_PATTERN.sub(" ", text).strip()


def l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return matrix / norms


def extract_structural_features(texts: Iterable[str]) -> np.ndarray:
    rows = []
    for raw in texts:
        length = max(len(raw), 1)
        rows.append(
            [
                np.log1p(len(raw)),
                sum(ch.isdigit() for ch in raw) / length,
                sum(ch.isupper() for ch in raw) / length,
                min(raw.count("!"), 5) / 5.0,
                1.0 if URL_PATTERN.search(raw) else 0.0,
                1.0 if PHONE_PATTERN.search(raw) else 0.0,
                min(len(CUE_PATTERN.findall(raw)), 5) / 5.0,
            ]
        )
    return np.asarray(rows, dtype=np.float64)


class TextFeatureExtractor:
    def __init__(
        self,
        max_features: int = 3000,
        svd_components: int = 16,
        struct_weight: float = 0.80,
        random_state: int = 42,
    ) -> None:
        self.struct_weight = struct_weight
        self.tfidf = TfidfVectorizer(
            preprocessor=clean_text,
            ngram_range=(1, 2),
            max_features=max_features,
            min_df=2,
            sublinear_tf=True,
        )
        self.svd = TruncatedSVD(n_components=svd_components, random_state=random_state)
        self.scaler = StandardScaler()

    def _combine(self, tfidf_matrix, texts: list[str], fit: bool) -> np.ndarray:
        if fit:
            svd_part = self.svd.fit_transform(tfidf_matrix)
            struct_part = self.scaler.fit_transform(extract_structural_features(texts))
        else:
            svd_part = self.svd.transform(tfidf_matrix)
            struct_part = self.scaler.transform(extract_structural_features(texts))
        svd_part = l2_normalize(svd_part)
        struct_part = l2_normalize(struct_part) * self.struct_weight
        return l2_normalize(np.hstack([svd_part, struct_part]))

    def fit_transform(self, texts: Iterable[str]) -> np.ndarray:
        items = list(texts)
        return self._combine(self.tfidf.fit_transform(items), items, fit=True)

    def transform(self, texts: Iterable[str]) -> np.ndarray:
        items = list(texts)
        return self._combine(self.tfidf.transform(items), items, fit=False)

    def get_tfidf_matrices(
        self, train_texts: Iterable[str], test_texts: Iterable[str]
    ) -> Tuple[object, object]:
        return (
            self.tfidf.transform(list(train_texts)),
            self.tfidf.transform(list(test_texts)),
        )
