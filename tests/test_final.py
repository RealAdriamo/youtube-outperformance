import sys, unittest, json
from pathlib import Path
import numpy as np, pandas as pd, joblib

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from advanced import (
    OUT,
    prepare,
    split,
    reference,
    transform,
    predict_bundle,
    NUM,
    CAT,
    TEXT,
    metrics,
)
from scenario import score_scenarios


class FinalChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sample = pd.read_csv(ROOT / "data/processed/videos_features.csv")
        cls.full = pd.read_csv(ROOT / "data/processed/videos_eligible.csv")

    def test_same_holdout_and_no_overlap(self):
        a, b, c, e, f, ab, _ = split(prepare(self.sample), prepare(self.full))
        old = pd.read_csv(ROOT / "outputs/model_test_predictions.csv")
        self.assertEqual(set(c.video_id), set(old.video_id))
        self.assertFalse(set(f.video_id) & set(c.video_id))
        self.assertFalse(set(e.video_id) & set(b.video_id))
        self.assertEqual(len(c), 352)

    def test_no_outcome_columns(self):
        self.assertFalse(
            set(NUM + CAT + TEXT)
            & {
                "view_count",
                "like_count",
                "comment_count",
                "outperformance_ratio",
                "log_outperformance",
                "strict_target",
                "breakout",
                "channel_median_views",
                "baseline_views",
            }
        )

    def test_predictions_reproduce(self):
        p = pd.read_csv(OUT / "training_only_predictions.csv")
        x = p[["video_id"]].merge(self.sample, on="video_id")
        bundle = joblib.load(OUT / "training_only_model.joblib")
        actual = predict_bundle(bundle, x)
        np.testing.assert_allclose(actual, p.prediction, rtol=1e-8, atol=1e-8)
        np.testing.assert_allclose(p.actual, np.log2(p.view_count / p.baseline_views))
        m = pd.read_csv(OUT / "training_only_test_metrics.csv")
        w = m[m.selected].iloc[0]
        self.assertAlmostEqual(metrics(p.actual, p.prediction)["r2"], w.r2)

    def test_scenarios_ignore_outcomes(self):
        x = self.sample.iloc[[0, 0]].copy()
        x["view_count"] = [1, 999999999]
        x["like_count"] = [0, 99999]
        x["comment_count"] = [0, 99999]
        r = score_scenarios(x)
        self.assertAlmostEqual(r.estimated_ratio.iloc[0], r.estimated_ratio.iloc[1])
        self.assertAlmostEqual(r.breakout_score.iloc[0], r.breakout_score.iloc[1])
        self.assertTrue((r.approx_lower <= r.estimated_ratio).all())


if __name__ == "__main__":
    unittest.main()
