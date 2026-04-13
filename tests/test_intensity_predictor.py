import importlib.util
import sys
import unittest
from pathlib import Path


def _load_intensity_predictor_module():
    module_path = Path(__file__).resolve().parents[1] / "modules" / "intensity_predictor.py"
    spec = importlib.util.spec_from_file_location("intensity_predictor", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


intensity_predictor = _load_intensity_predictor_module()


class PredictIntensityTests(unittest.TestCase):
    def test_predict_intensity_default_behavior_matches_full_order(self) -> None:
        prototypes = {
            "low": [0.0, 0.0, 0.0, 0.0],
            "medium": [70.0, 0.0, 0.0, 0.0],
            "high": [10.0, 0.0, 0.0, 0.0],
            "extra_high": [200.0, 0.0, 0.0, 0.0],
        }
        profile = [12.0, 0.0, 0.0, 0.0]

        default_prediction = intensity_predictor.predict_intensity(profile, prototypes)
        explicit_full_prediction = intensity_predictor.predict_intensity(
            profile,
            prototypes,
            allowed_intensities=intensity_predictor.INTENSITY_ORDER,
        )

        self.assertEqual(default_prediction, "high")
        self.assertEqual(default_prediction, explicit_full_prediction)


if __name__ == "__main__":
    unittest.main()
