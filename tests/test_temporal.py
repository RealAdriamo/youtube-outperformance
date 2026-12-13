import sys, unittest
from pathlib import Path
import numpy as np, pandas as pd, joblib
from sklearn.metrics import r2_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from advanced import OUT
from temporal_upgrade import predict_temporal


class TemporalChecks(unittest.TestCase):
    def test_saved_predictions(self):
        p = pd.read_csv(OUT / "temporal_selected_predictions.csv")
        sample = pd.read_csv(ROOT / "data/processed/videos_features.csv")
        x = p[["video_id"]].merge(sample, on="video_id", validate="one_to_one")
        bundle = joblib.load(OUT / "temporal_model.joblib")
        old = joblib.load(OUT / "training_only_model.joblib")
        np.testing.assert_allclose(
            p.prediction, predict_temporal(bundle, x, old), rtol=1e-7, atol=1e-7
        )
        self.assertFalse(set(bundle["train"].video_id) & set(p.video_id))
        v = pd.read_csv(OUT / "temporal_validation_metrics.csv")
        self.assertEqual(
            bundle["winner"], v.sort_values("r2", ascending=False).model.iloc[0]
        )
        m = pd.read_csv(OUT / "temporal_test_metrics.csv")
        self.assertAlmostEqual(
            r2_score(p.actual, p.prediction), m.loc[m.selected, "r2"].iloc[0]
        )


if __name__ == "__main__":
    unittest.main()
