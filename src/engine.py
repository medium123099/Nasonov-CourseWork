from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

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
from main import build_features, compute_metrics, load_sms_dataset, split_dataset_three_way, verdict_for
from preprocessing import TextFeatureExtractor


@dataclass(frozen=True)
class TrainReport:
    accuracy: float
    precision: float
    recall: float
    f1: float
    train_time: float
    n_detectors: int


@dataclass(frozen=True)
class Verdict:
    label: str
    score: float
    is_spam: bool


class SpamFilter:
    def __init__(self) -> None:
        self.extractor: TextFeatureExtractor | None = None
        self.classifier: NegativeSelectionClassifier | None = None

    @property
    def ready(self) -> bool:
        return self.extractor is not None and self.classifier is not None

    def train(
        self,
        dataset_path: Path,
        n_detectors: int = BEST_N_DETECTORS,
        r_self: float = BEST_R_SELF,
        mutation_scale: float = BEST_MUTATION_SCALE,
        overlap_factor: float = BEST_OVERLAP_FACTOR,
        p_guided: float = BEST_P_GUIDED,
        mutation_multiplier: float = BEST_MUTATION_MULTIPLIER,
        max_attempts: int = BEST_MAX_ATTEMPTS,
    ) -> TrainReport:
        texts, labels = load_sms_dataset(dataset_path)
        train_txt, _val_txt, test_txt, y_train, _y_val, y_test = split_dataset_three_way(texts, labels)
        extractor, X_train, X_test = build_features(train_txt, test_txt)

        classifier = NegativeSelectionClassifier(
            n_detectors=n_detectors,
            r_self=r_self,
            max_attempts=max_attempts,
            mutation_scale=mutation_scale,
            overlap_factor=overlap_factor,
            p_guided=p_guided,
            mutation_multiplier=mutation_multiplier,
            random_state=42,
        )
        classifier.fit(X_train, y_train)
        scores = compute_metrics(y_test, classifier.predict(X_test))

        self.extractor = extractor
        self.classifier = classifier
        return TrainReport(
            accuracy=scores["accuracy"],
            precision=scores["precision"],
            recall=scores["recall"],
            f1=scores["f1"],
            train_time=classifier.stats_.train_time_sec,
            n_detectors=classifier.stats_.n_detectors,
        )

    def classify(self, text: str) -> Verdict:
        if not self.ready:
            raise RuntimeError("Модель не обучена")
        score = float(self.classifier.decision_function(self.extractor.transform([text]))[0])
        return Verdict(label=verdict_for(score), score=score, is_spam=score >= 0.0)
