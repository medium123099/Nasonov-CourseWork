from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

import numpy as np

# Параметры из CUDA-эксперимента
BEST_N_DETECTORS = 2000
BEST_R_SELF = 0.1375555794
BEST_MUTATION_SCALE = 0.0394
BEST_OVERLAP_FACTOR = 0.3313275143
BEST_P_GUIDED = 0.9378560308
BEST_MUTATION_MULTIPLIER = 2.6447199637
BEST_MAX_ATTEMPTS = 50000


@dataclass
class DetectorStats:
    n_detectors: int
    n_candidates_tested: int
    n_rejected_self: int
    n_rejected_overlap: int
    mean_radius: float
    train_time_sec: float


class NegativeSelectionClassifier:
    def __init__(
        self,
        n_detectors: int = BEST_N_DETECTORS,
        r_self: float = BEST_R_SELF,
        max_attempts: int = BEST_MAX_ATTEMPTS,
        mutation_scale: float = BEST_MUTATION_SCALE,
        overlap_factor: float = BEST_OVERLAP_FACTOR,
        p_guided: float = BEST_P_GUIDED,
        mutation_multiplier: float = BEST_MUTATION_MULTIPLIER,
        random_state: int = 42,
    ) -> None:
        self.n_detectors = n_detectors
        self.r_self = r_self
        self.max_attempts = max_attempts
        self.mutation_scale = mutation_scale
        self.overlap_factor = overlap_factor
        self.p_guided = p_guided
        self.mutation_multiplier = mutation_multiplier
        self.random_state = random_state
        self.detectors_: Optional[np.ndarray] = None
        self.radii_: Optional[np.ndarray] = None
        self.self_samples_: Optional[np.ndarray] = None
        self.stats_: Optional[DetectorStats] = None

    @staticmethod
    def _unit(vec: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0.0 else vec

    @staticmethod
    def _distances(point: np.ndarray, matrix: np.ndarray) -> np.ndarray:
        diff = matrix - point
        return np.sqrt(np.einsum("ij,ij->i", diff, diff))

    def _sample_candidate(
        self,
        rng: np.random.Generator,
        self_samples: np.ndarray,
        anchors: Optional[np.ndarray],
        dim: int,
    ) -> np.ndarray:
        u = rng.random()
        if anchors is not None and len(anchors) > 0:
            # Соотношение кроссовера и разведки 2:1
            p_guided = float(np.clip(self.p_guided, 0.0, 1.0))
            p_cross = p_guided + (1.0 - p_guided) * (2.0 / 3.0)
            if u < p_guided:
                base = anchors[rng.integers(0, len(anchors))]
                return self._unit(base + rng.normal(0.0, self.mutation_scale, size=dim))
            if u < p_cross:
                i, j = rng.integers(0, len(self_samples), size=2)
                alpha = rng.uniform(-0.5, 1.5)
                base = alpha * self_samples[i] + (1.0 - alpha) * self_samples[j]
                return self._unit(
                    base + rng.normal(0.0, self.mutation_scale * self.mutation_multiplier, size=dim)
                )
            return self._unit(rng.normal(0.0, 1.0, size=dim))

        # Одноклассовый режим
        if u < (2.0 / 3.0):
            i, j = rng.integers(0, len(self_samples), size=2)
            alpha = rng.uniform(-0.5, 1.5)
            base = alpha * self_samples[i] + (1.0 - alpha) * self_samples[j]
            return self._unit(
                base + rng.normal(0.0, self.mutation_scale * self.mutation_multiplier, size=dim)
            )
        return self._unit(rng.normal(0.0, 1.0, size=dim))

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        use_guided_sampling: bool = True,
    ) -> "NegativeSelectionClassifier":
        started = time.perf_counter()
        rng = np.random.default_rng(self.random_state)

        self_samples = np.asarray(X_train[y_train == 0], dtype=np.float64)
        anchors = (
            np.asarray(X_train[y_train == 1], dtype=np.float64)
            if use_guided_sampling
            else None
        )
        self.self_samples_ = self_samples
        dim = self_samples.shape[1]

        capacity = max(self.n_detectors, 1)
        centers = np.empty((capacity, dim), dtype=np.float64)
        radii = np.empty(capacity, dtype=np.float64)
        count = 0
        attempts = 0
        rejected_self = 0
        rejected_overlap = 0

        while count < self.n_detectors and attempts < self.max_attempts:
            attempts += 1
            candidate = self._sample_candidate(rng, self_samples, anchors, dim)

            min_self = float(np.min(self._distances(candidate, self_samples)))
            if min_self <= self.r_self:
                rejected_self += 1
                continue

            radius = min_self - self.r_self

            if count and self.overlap_factor > 0.0:
                gaps = self._distances(candidate, centers[:count])
                if np.any(gaps < radii[:count] * self.overlap_factor):
                    rejected_overlap += 1
                    continue

            centers[count] = candidate
            radii[count] = radius
            count += 1

        self.detectors_ = centers[:count].copy()
        self.radii_ = radii[:count].copy()
        self.stats_ = DetectorStats(
            n_detectors=count,
            n_candidates_tested=attempts,
            n_rejected_self=rejected_self,
            n_rejected_overlap=rejected_overlap,
            mean_radius=float(np.mean(self.radii_)) if count else 0.0,
            train_time_sec=time.perf_counter() - started,
        )
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        if self.detectors_ is None or self.radii_ is None or len(self.detectors_) == 0:
            return np.full(len(X), -1.0, dtype=np.float64)
        X = np.asarray(X, dtype=np.float64)
        dists = np.sqrt(np.maximum(0.0, 2.0 - 2.0 * (X @ self.detectors_.T)))
        margins = (self.radii_[None, :] - dists) / (self.radii_[None, :] + 1e-8)
        return np.max(margins, axis=1)

    def predict(self, X: np.ndarray, threshold: float = 0.0) -> np.ndarray:
        return (self.decision_function(X) >= threshold).astype(np.int64)
