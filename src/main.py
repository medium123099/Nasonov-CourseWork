from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from immune_classifier import (
    BEST_MAX_ATTEMPTS,
    BEST_MUTATION_MULTIPLIER,
    BEST_MUTATION_SCALE,
    BEST_N_DETECTORS,
    BEST_OVERLAP_FACTOR,
    BEST_P_GUIDED,
    BEST_R_SELF,
    NegativeSelectionClassifier,
)
from preprocessing import TextFeatureExtractor, clean_text

ROOT = Path(__file__).resolve().parent.parent


def find_dataset() -> Path:
    candidates = [
        ROOT / "data" / "SMSSpamCollection",
        Path(__file__).resolve().parent / "SMSSpamCollection",
        Path.cwd() / "SMSSpamCollection",
        Path.cwd() / "data" / "SMSSpamCollection",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return candidates[0]


DEFAULT_DATASET = find_dataset()


def load_sms_dataset(path: Path = DEFAULT_DATASET) -> Tuple[list[str], np.ndarray]:
    frame = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["label", "text"],
        encoding="utf-8",
        quoting=3,
    )
    texts = frame["text"].astype(str).tolist()
    labels = (frame["label"].str.strip().str.lower() == "spam").astype(np.int64).to_numpy()
    return texts, labels


def split_dataset(texts: list[str], labels: np.ndarray):
    return train_test_split(texts, labels, test_size=0.2, random_state=42, stratify=labels)


def split_dataset_three_way(
    texts: list[str],
    labels: np.ndarray,
    n_splits: int = 20,
    val_folds: int = 3,
    test_folds: int = 3,
    random_state: int = 42,
):
    groups = np.array([clean_text(t) for t in texts], dtype=object)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    folds = [val_idx for _, val_idx in sgkf.split(np.zeros(len(texts)), labels, groups)]

    test_idx = np.sort(np.concatenate(folds[:test_folds]))
    val_idx = np.sort(np.concatenate(folds[test_folds : test_folds + val_folds]))
    train_idx = np.sort(np.concatenate(folds[test_folds + val_folds :]))

    train_texts = [texts[i] for i in train_idx]
    val_texts = [texts[i] for i in val_idx]
    test_texts = [texts[i] for i in test_idx]
    return train_texts, val_texts, test_texts, labels[train_idx], labels[val_idx], labels[test_idx]


def build_features(train_texts, *other_texts):
    extractor = TextFeatureExtractor(max_features=3000, svd_components=16, struct_weight=0.80)
    X_train = extractor.fit_transform(train_texts)
    transformed = [extractor.transform(t) for t in other_texts]
    return (extractor, X_train, *transformed)


def compute_metrics(y_true, y_pred) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def verdict_for(score: float) -> str:
    return "СПАМ (Non-Self)" if score >= 0.0 else "ОБЫЧНОЕ (Self)"


def run(
    dataset_path: Path,
    n_detectors: int,
    r_self: float,
    mutation_scale: float,
    overlap_factor: float,
    p_guided: float,
    mutation_multiplier: float,
    max_attempts: int,
    message: str | None,
) -> None:
    texts, labels = load_sms_dataset(dataset_path)
    train_txt, _val_txt, test_txt, y_train, _y_val, y_test = split_dataset_three_way(texts, labels)
    extractor, X_train, X_test = build_features(train_txt, test_txt)

    clf = NegativeSelectionClassifier(
        n_detectors=n_detectors,
        r_self=r_self,
        max_attempts=max_attempts,
        mutation_scale=mutation_scale,
        overlap_factor=overlap_factor,
        p_guided=p_guided,
        mutation_multiplier=mutation_multiplier,
        random_state=42,
    )
    clf.fit(X_train, y_train)
    scores = compute_metrics(y_test, clf.predict(X_test))

    print(f"Обучено детекторов: {clf.stats_.n_detectors} за {clf.stats_.train_time_sec:.3f} с")
    print(f"Отбраковано кандидатов как «свои»: {clf.stats_.n_rejected_self}")
    print(f"Accuracy:  {scores['accuracy']:.4f}")
    print(f"Precision: {scores['precision']:.4f}")
    print(f"Recall:    {scores['recall']:.4f}")
    print(f"F1-score:  {scores['f1']:.4f}")

    if message:
        score = float(clf.decision_function(extractor.transform([message]))[0])
        print(f"\nСообщение: {message}")
        print(f"Результат: {verdict_for(score)} (оценка активации = {score:+.4f})")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Иммунный классификатор спама (V-detector)")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--detectors", type=int, default=BEST_N_DETECTORS)
    parser.add_argument("--r-self", type=float, default=BEST_R_SELF)
    parser.add_argument("--mutation-scale", type=float, default=BEST_MUTATION_SCALE)
    parser.add_argument("--overlap-factor", type=float, default=BEST_OVERLAP_FACTOR)
    parser.add_argument("--p-guided", type=float, default=BEST_P_GUIDED)
    parser.add_argument("--mutation-multiplier", type=float, default=BEST_MUTATION_MULTIPLIER)
    parser.add_argument("--max-attempts", type=int, default=BEST_MAX_ATTEMPTS)
    parser.add_argument("--message", type=str, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        args.data,
        args.detectors,
        args.r_self,
        args.mutation_scale,
        args.overlap_factor,
        args.p_guided,
        args.mutation_multiplier,
        args.max_attempts,
        args.message,
    )
