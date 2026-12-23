import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from engine import SpamFilter
from immune_classifier import NegativeSelectionClassifier
from main import DEFAULT_DATASET, build_features, compute_metrics, load_sms_dataset, split_dataset
from preprocessing import clean_text, extract_structural_features

SPAM = "URGENT! You have won a FREE prize! Txt CLAIM to 81010 now! www.dbuk.net"
HAM = "Hey, are we still meeting at the library at 5pm to review the coursework?"


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        texts, labels = load_sms_dataset(DEFAULT_DATASET)
        train_txt, test_txt, cls.y_train, cls.y_test = split_dataset(texts, labels)
        cls.extractor, cls.X_train, cls.X_test = build_features(train_txt, test_txt)

    def test_dataset_size_and_balance(self):
        texts, labels = load_sms_dataset(DEFAULT_DATASET)
        self.assertEqual(len(texts), 5574)
        self.assertEqual(int(labels.sum()), 747)

    def test_clean_text_replaces_urls_and_phones(self):
        cleaned = clean_text("Call 0800-555-0199 or visit www.example.com NOW!")
        self.assertIn("urltoken", cleaned)
        self.assertIn("phonetoken", cleaned)
        self.assertEqual(cleaned, cleaned.lower())

    def test_structural_features_shape_and_flags(self):
        features = extract_structural_features([SPAM, HAM])
        self.assertEqual(features.shape, (2, 7))
        self.assertEqual(features[0, 4], 1.0)
        self.assertEqual(features[1, 4], 0.0)
        self.assertTrue(np.all(features[:, 1:4] >= 0.0))

    def test_vectors_are_unit_length(self):
        self.assertEqual(self.X_train.shape[1], 23)
        self.assertTrue(np.allclose(np.linalg.norm(self.X_train, axis=1), 1.0))
        self.assertTrue(np.allclose(np.linalg.norm(self.X_test, axis=1), 1.0))

    def test_detectors_do_not_cover_self_samples(self):
        clf = NegativeSelectionClassifier(n_detectors=300, r_self=0.12, random_state=42)
        clf.fit(self.X_train, self.y_train)
        scores = clf.decision_function(clf.self_samples_[:500])
        self.assertLess(float(np.mean(scores >= 0.0)), 0.05)

    def test_training_is_deterministic(self):
        a = NegativeSelectionClassifier(n_detectors=200, r_self=0.12, random_state=42).fit(self.X_train, self.y_train)
        b = NegativeSelectionClassifier(n_detectors=200, r_self=0.12, random_state=42).fit(self.X_train, self.y_train)
        self.assertTrue(np.array_equal(a.detectors_, b.detectors_))
        self.assertTrue(np.array_equal(a.predict(self.X_test), b.predict(self.X_test)))

    def test_detector_count_and_radii(self):
        clf = NegativeSelectionClassifier(n_detectors=250, r_self=0.12, random_state=42)
        clf.fit(self.X_train, self.y_train)
        self.assertEqual(clf.stats_.n_detectors, 250)
        self.assertTrue(np.all(clf.radii_ > 0.0))

    def test_quality_on_holdout(self):
        clf = NegativeSelectionClassifier(n_detectors=1600, r_self=0.12, random_state=42)
        clf.fit(self.X_train, self.y_train)
        scores = compute_metrics(self.y_test, clf.predict(self.X_test))
        self.assertGreater(scores["accuracy"], 0.98)
        self.assertGreater(scores["f1"], 0.94)
        self.assertGreater(scores["precision"], 0.95)

    def test_large_r_self_destroys_recall(self):
        clf_opt = NegativeSelectionClassifier(n_detectors=300, random_state=42).fit(self.X_train, self.y_train)
        clf_big = NegativeSelectionClassifier(n_detectors=300, r_self=0.65, max_attempts=20000, random_state=42).fit(self.X_train, self.y_train)
        rec_opt = compute_metrics(self.y_test, clf_opt.predict(self.X_test))["recall"]
        rec_big = compute_metrics(self.y_test, clf_big.predict(self.X_test))["recall"]
        self.assertLess(rec_big, 0.2)
        self.assertLess(rec_big, rec_opt - 0.5)

    def test_untrained_classifier_predicts_self(self):
        clf = NegativeSelectionClassifier()
        self.assertTrue(np.all(clf.decision_function(np.zeros((3, 23))) == -1.0))


class SpamFilterTests(unittest.TestCase):
    def test_requires_training(self):
        with self.assertRaises(RuntimeError):
            SpamFilter().classify(SPAM)

    def test_end_to_end(self):
        engine = SpamFilter()
        report = engine.train(DEFAULT_DATASET, 800, 0.12)
        self.assertEqual(report.n_detectors, 800)
        self.assertGreater(report.accuracy, 0.98)
        self.assertTrue(engine.classify(SPAM).is_spam)
        self.assertFalse(engine.classify(HAM).is_spam)


if __name__ == "__main__":
    unittest.main()
