from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

import plots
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
from main import (
    DEFAULT_DATASET,
    build_features,
    compute_metrics,
    load_sms_dataset,
    split_dataset_three_way,
)

R_SELF_GRID = [0.02, 0.05, 0.08, 0.12, 0.1376, 0.16, 0.20, 0.26, 0.34, 0.44]
N_GRID = [100, 200, 400, 600, 800, 1200, 1600, 2000]
STABILITY_SEEDS = [42, 100, 202, 303, 404]


def timed_predict(model, X):
    started = time.perf_counter()
    result = model.predict(X)
    return result, time.perf_counter() - started


def experiment_r_self(X_train, y_train, X_val, y_val) -> list[dict]:
    rows = []
    for r in R_SELF_GRID:
        clf = NegativeSelectionClassifier(
            n_detectors=BEST_N_DETECTORS,
            r_self=r,
            max_attempts=BEST_MAX_ATTEMPTS,
            mutation_scale=BEST_MUTATION_SCALE,
            overlap_factor=BEST_OVERLAP_FACTOR,
            p_guided=BEST_P_GUIDED,
            mutation_multiplier=BEST_MUTATION_MULTIPLIER,
            random_state=42,
        )
        clf.fit(X_train, y_train, use_guided_sampling=True)
        pred = clf.predict(X_val)
        tn, fp, _, _ = confusion_matrix(y_val, pred).ravel()
        rows.append(
            {
                "r_self": r,
                **compute_metrics(y_val, pred),
                "fpr": float(fp / (fp + tn)),
                "n_detectors": clf.stats_.n_detectors,
                "mean_radius": clf.stats_.mean_radius,
                "train_time": clf.stats_.train_time_sec,
            }
        )
    return rows


def experiment_detectors(X_train, y_train, X_val, y_val, r_self: float) -> list[dict]:
    rows = []
    for n in N_GRID:
        clf = NegativeSelectionClassifier(
            n_detectors=n,
            r_self=r_self,
            max_attempts=BEST_MAX_ATTEMPTS,
            mutation_scale=BEST_MUTATION_SCALE,
            overlap_factor=BEST_OVERLAP_FACTOR,
            p_guided=BEST_P_GUIDED,
            mutation_multiplier=BEST_MUTATION_MULTIPLIER,
            random_state=42,
        )
        clf.fit(X_train, y_train, use_guided_sampling=True)
        pred, predict_time = timed_predict(clf, X_val)
        rows.append(
            {
                "n_target": n,
                "n_actual": clf.stats_.n_detectors,
                **compute_metrics(y_val, pred),
                "train_time": clf.stats_.train_time_sec,
                "predict_time": predict_time,
                "rejected_self": clf.stats_.n_rejected_self,
                "rejected_overlap": clf.stats_.n_rejected_overlap,
            }
        )
    return rows


def vdetector_row(name: str, clf: NegativeSelectionClassifier, X_eval, y_eval, features_desc: str):
    started = time.perf_counter()
    scores = clf.decision_function(X_eval)
    pred = (scores >= 0.0).astype(np.int64)
    elapsed = time.perf_counter() - started
    row = {
        "model": name,
        "features": features_desc,
        "n_detectors": clf.stats_.n_detectors,
        "max_attempts": clf.max_attempts,
        **compute_metrics(y_eval, pred),
        "roc_auc": float(roc_auc_score(y_eval, scores)),
        "train_time": clf.stats_.train_time_sec,
        "predict_time": elapsed,
    }
    return row, pred, scores


def experiment_stability(X_train, y_train, X_test, y_test, params: dict) -> dict:
    runs = []
    for seed in STABILITY_SEEDS:
        clf = NegativeSelectionClassifier(
            n_detectors=params["n_detectors"],
            r_self=params["r_self"],
            max_attempts=params["max_attempts"],
            mutation_scale=params["mutation_scale"],
            overlap_factor=params["overlap_factor"],
            p_guided=params["p_guided"],
            mutation_multiplier=params["mutation_multiplier"],
            random_state=seed,
        )
        clf.fit(X_train, y_train, use_guided_sampling=True)
        row, _, _ = vdetector_row(
            f"seed={seed}",
            clf,
            X_test,
            y_test,
            "23 признака (SVD + структурные)",
        )
        row["random_state"] = seed
        runs.append(row)

    def agg(key: str) -> dict:
        vals = np.array([r[key] for r in runs], dtype=np.float64)
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1))}

    return {
        "seeds": STABILITY_SEEDS,
        "runs": runs,
        "accuracy": agg("accuracy"),
        "precision": agg("precision"),
        "recall": agg("recall"),
        "f1": agg("f1"),
        "roc_auc": agg("roc_auc"),
        "train_time": agg("train_time"),
        "predict_time": agg("predict_time"),
    }


def run(
    output: Path,
    fixed_r_self: float | None = BEST_R_SELF,
    fixed_detectors: int | None = BEST_N_DETECTORS,
) -> dict:
    texts, labels = load_sms_dataset(DEFAULT_DATASET)
    train_txt, val_txt, test_txt, y_train, y_val, y_test = split_dataset_three_way(texts, labels)
    extractor, X_train, X_val, X_test = build_features(train_txt, val_txt, test_txt)

    r_rows = experiment_r_self(X_train, y_train, X_val, y_val)
    best_r = fixed_r_self if fixed_r_self is not None else max(r_rows, key=lambda d: d["f1"])["r_self"]

    n_rows = experiment_detectors(X_train, y_train, X_val, y_val, best_r)
    best_n = fixed_detectors if fixed_detectors is not None else max(n_rows, key=lambda d: d["f1"])["n_target"]

    final = NegativeSelectionClassifier(
        n_detectors=best_n,
        r_self=best_r,
        max_attempts=BEST_MAX_ATTEMPTS,
        mutation_scale=BEST_MUTATION_SCALE,
        overlap_factor=BEST_OVERLAP_FACTOR,
        p_guided=BEST_P_GUIDED,
        mutation_multiplier=BEST_MUTATION_MULTIPLIER,
        random_state=42,
    )
    final.fit(X_train, y_train, use_guided_sampling=True)
    final_row, final_pred, final_scores = vdetector_row(
        "V-detector (разработанный)",
        final,
        X_test,
        y_test,
        "23 признака (SVD + структурные)",
    )

    base = NegativeSelectionClassifier(
        n_detectors=best_n,
        r_self=best_r,
        max_attempts=BEST_MAX_ATTEMPTS,
        mutation_scale=BEST_MUTATION_SCALE,
        overlap_factor=BEST_OVERLAP_FACTOR,
        p_guided=0.0,
        mutation_multiplier=BEST_MUTATION_MULTIPLIER,
        random_state=42,
    )
    base.fit(X_train, y_train, use_guided_sampling=False)
    base_row, _, _ = vdetector_row(
        "V-detector (базовый одноклассовый)",
        base,
        X_test,
        y_test,
        "23 признака (SVD + структурные)",
    )

    comparison = [final_row, base_row]
    roc_data = {final_row["model"]: roc_curve(y_test, final_scores)[:2]}
    aucs = {final_row["model"]: final_row["roc_auc"]}

    tfidf_train, tfidf_test = extractor.get_tfidf_matrices(train_txt, test_txt)
    baselines = [
        ("Multinomial Naive Bayes", MultinomialNB(alpha=0.5)),
        ("Логистическая регрессия", LogisticRegression(max_iter=1000, C=2.0)),
        ("Метод опорных векторов (Linear SVM)", LinearSVC(C=1.0, random_state=42)),
    ]
    for name, model in baselines:
        started = time.perf_counter()
        model.fit(tfidf_train, y_train)
        fit_time = time.perf_counter() - started
        pred, predict_time = timed_predict(model, tfidf_test)
        if hasattr(model, "predict_proba"):
            scores = model.predict_proba(tfidf_test)[:, 1]
        else:
            scores = model.decision_function(tfidf_test)
        auc = float(roc_auc_score(y_test, scores))
        comparison.append(
            {
                "model": name,
                "features": f"TF-IDF ({tfidf_train.shape[1]} признаков)",
                **compute_metrics(y_test, pred),
                "roc_auc": auc,
                "train_time": fit_time,
                "predict_time": predict_time,
            }
        )
        roc_data[name] = roc_curve(y_test, scores)[:2]
        aucs[name] = auc

    cm = confusion_matrix(y_test, final_pred)

    best_params = {
        "r_self": best_r,
        "n_detectors": best_n,
        "max_attempts": BEST_MAX_ATTEMPTS,
        "mutation_scale": BEST_MUTATION_SCALE,
        "overlap_factor": BEST_OVERLAP_FACTOR,
        "p_guided": BEST_P_GUIDED,
        "mutation_multiplier": BEST_MUTATION_MULTIPLIER,
        "actual_detectors": final.stats_.n_detectors,
        "candidates_tested": final.stats_.n_candidates_tested,
        "rejected_self": final.stats_.n_rejected_self,
        "rejected_overlap": final.stats_.n_rejected_overlap,
        "mean_radius": final.stats_.mean_radius,
    }

    stability = experiment_stability(X_train, y_train, X_test, y_test, best_params)

    summary = {
        "dataset": {
            "total": len(texts),
            "ham": int(np.sum(labels == 0)),
            "spam": int(np.sum(labels == 1)),
            "train_size": len(train_txt),
            "val_size": len(val_txt),
            "test_size": len(test_txt),
            "train_ham": int(np.sum(y_train == 0)),
            "train_spam": int(np.sum(y_train == 1)),
            "val_ham": int(np.sum(y_val == 0)),
            "val_spam": int(np.sum(y_val == 1)),
            "test_ham": int(np.sum(y_test == 0)),
            "test_spam": int(np.sum(y_test == 1)),
            "split_strategy": "StratifiedGroupKFold (20 folds; 14/3/3 ~ 70/15/15) by clean_text",
            "feature_dim": int(X_train.shape[1]),
            "tfidf_dim": int(tfidf_train.shape[1]),
        },
        "best_params": best_params,
        "confusion_matrix": cm.tolist(),
        "r_self_experiment": r_rows,
        "n_detectors_experiment": n_rows,
        "stability": stability,
        "comparison": comparison,
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    plots.draw_static_figures()
    plots.draw_experiment_figures(summary)
    plots.draw_confusion_roc(cm, roc_data, aucs)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Эксперименты и рисунки для курсовой работы")
    parser.add_argument("--output", type=Path, default=plots.RES_DIR / "metrics.json")
    parser.add_argument("--r-self", type=float, default=BEST_R_SELF)
    parser.add_argument("--detectors", type=int, default=BEST_N_DETECTORS)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    result = run(args.output, args.r_self, args.detectors)
    print(json.dumps(result["comparison"], ensure_ascii=False, indent=2))
    print("\nStability (5 seeds) F1:", result["stability"]["f1"])
    print("Stability (5 seeds) train_time:", result["stability"]["train_time"])
