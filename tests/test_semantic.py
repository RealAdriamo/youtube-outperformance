import sys, unittest, tempfile
from pathlib import Path
import numpy as np, pandas as pd, joblib
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from semantic_upgrade import OUT, predict_semantic


class SemanticTests(unittest.TestCase):
    def test_reproduce_and_no_query_outcome(self):
        p = pd.read_csv(OUT / "semantic_selected_predictions.csv")
        d = pd.read_csv(ROOT / "data/processed/videos_features.csv")
        x = p[["video_id"]].merge(d, on="video_id")
        b = joblib.load(OUT / "semantic_model.joblib")
        old = joblib.load(OUT / "training_only_model.joblib")
        t = joblib.load(OUT / "temporal_model.joblib")
        self.assertFalse(set(x.video_id) & set(b["train"].video_id))
        np.testing.assert_allclose(
            p.prediction, predict_semantic(b, x, old, t), atol=1e-6, rtol=1e-6
        )
        q = x.iloc[:2].copy()
        a = predict_semantic(b, q, old, t)
        q["view_count"] = 99999999
        q["like_count"] = 9999
        q["comment_count"] = 3333
        np.testing.assert_allclose(a, predict_semantic(b, q, old, t), atol=1e-6)
        val = pd.read_csv(OUT / "semantic_validation_metrics.csv")
        self.assertEqual(b["winner"], val.iloc[0].model)
        n = pd.read_csv(OUT / "semantic_neighbors.csv")
        self.assertFalse(set(n.reference_id) & set(x.video_id))
        self.assertTrue((n.video_id != n.reference_id).all())


if __name__ == "__main__":
    unittest.main()
