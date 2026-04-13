import json
import subprocess
import tempfile
import unittest
from pathlib import Path


class AggregateEvalResultsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def _write_json(self, path: Path, payload: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2) + "\n")

    def test_cli_aggregates_platform_results_into_single_summary(self) -> None:
        tiktok_dir = self.tmp_path / "tiktok"
        youtube_dir = self.tmp_path / "youtube"
        output_dir = self.tmp_path / "out"

        self._write_json(
            tiktok_dir / "Ours-edited.json",
            {
                "method": "Ours-edited",
                "coverage": 2,
                "total": 2,
                "style_personalization": {
                    "cpa_clip": {"mean": 0.2, "std": 0.1},
                    "cpa_style": {"mean": 0.4, "std": 0.0},
                    "group_mean": 0.5,
                },
            },
        )
        self._write_json(
            youtube_dir / "Ours-edited.json",
            {
                "method": "Ours-edited",
                "coverage": 1,
                "total": 1,
                "style_personalization": {
                    "cpa_clip": {"mean": 0.5, "std": 0.0},
                    "cpa_style": {"mean": 0.1, "std": 0.0},
                    "group_mean": 0.5,
                },
            },
        )
        self._write_json(
            tiktok_dir / "hecate.json",
            {
                "method": "hecate",
                "coverage": 2,
                "total": 2,
                "style_personalization": {
                    "cpa_clip": {"mean": 0.1, "std": 0.0},
                    "cpa_style": {"mean": 0.2, "std": 0.0},
                    "group_mean": 0.5,
                },
            },
        )
        self._write_json(
            youtube_dir / "hecate.json",
            {
                "method": "hecate",
                "coverage": 1,
                "total": 1,
                "style_personalization": {
                    "cpa_clip": {"mean": 0.2, "std": 0.0},
                    "cpa_style": {"mean": 0.3, "std": 0.0},
                    "group_mean": 0.5,
                },
            },
        )

        subprocess.run(
            [
                "python",
                "scripts/aggregate_eval_results.py",
                "--input-dirs",
                str(tiktok_dir),
                str(youtube_dir),
                "--output-dir",
                str(output_dir),
            ],
            cwd=Path(__file__).resolve().parents[1],
            check=True,
        )

        comparison = json.loads((output_dir / "comparison.json").read_text())
        ours = next(item for item in comparison if item["method"] == "Ours-edited")
        hecate = next(item for item in comparison if item["method"] == "hecate")

        self.assertEqual(ours["coverage"], 3)
        self.assertEqual(ours["total"], 3)
        self.assertEqual(hecate["coverage"], 3)
        self.assertAlmostEqual(ours["style_personalization"]["cpa_clip"]["mean"], 0.3)
        self.assertAlmostEqual(ours["style_personalization"]["cpa_style"]["mean"], 0.3)
        self.assertAlmostEqual(hecate["style_personalization"]["cpa_clip"]["mean"], 0.1333, places=4)
        self.assertAlmostEqual(hecate["style_personalization"]["cpa_style"]["mean"], 0.2333, places=4)
        self.assertIn("group_mean", ours["style_personalization"])

    def test_cli_preserves_additional_numeric_metric_fields(self) -> None:
        tiktok_dir = self.tmp_path / "tiktok_iud"
        youtube_dir = self.tmp_path / "youtube_iud"
        output_dir = self.tmp_path / "out_iud"

        self._write_json(
            tiktok_dir / "Ours.json",
            {
                "method": "Ours",
                "coverage": 4,
                "total": 4,
                "style_personalization_legacy": {
                    "iud": {"mean": 0.2, "n_multi_user_videos": 3},
                    "group_mean": 0.5,
                },
            },
        )
        self._write_json(
            youtube_dir / "Ours.json",
            {
                "method": "Ours",
                "coverage": 2,
                "total": 2,
                "style_personalization_legacy": {
                    "iud": {"mean": 0.4, "n_multi_user_videos": 2},
                    "group_mean": 0.5,
                },
            },
        )

        subprocess.run(
            [
                "python",
                "scripts/aggregate_eval_results.py",
                "--input-dirs",
                str(tiktok_dir),
                str(youtube_dir),
                "--output-dir",
                str(output_dir),
            ],
            cwd=Path(__file__).resolve().parents[1],
            check=True,
        )

        aggregated = json.loads((output_dir / "Ours.json").read_text())
        self.assertAlmostEqual(aggregated["style_personalization_legacy"]["iud"]["mean"], 0.2667, places=4)
        self.assertEqual(aggregated["style_personalization_legacy"]["iud"]["n_multi_user_videos"], 5)


if __name__ == "__main__":
    unittest.main()
