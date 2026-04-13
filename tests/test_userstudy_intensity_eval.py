import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from modules import userstudy_intensity_eval as intensity_eval


def _load_eval_script_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_userstudy_intensity.py"
    spec = importlib.util.spec_from_file_location("evaluate_userstudy_intensity", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


evaluate_userstudy_intensity_script = _load_eval_script_module()


class UserStudyIntensityEvalTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)
        self.dataset_root = self.tmp_path / "imgs" / "UserStudy"
        self.history_root = self.tmp_path / "imgs" / "UserStudy_hisclick"
        self.reference_root = self.tmp_path / "imgs" / "thumbnail_ref"
        self.artifacts_dir = self.tmp_path / "artifacts" / "intensity_predictor"
        self.output_dir = self.tmp_path / "output" / "moduleB_result" / "intensity_eval"
        self.csv_path = self.tmp_path / "output" / "moduleB_result" / "moduleB_original_result.csv"

        self._write_dataset_payload(
            "Youtube",
            {
                "123.0": {"yv1": ["shot_frames/yv1/frame1.jpg"]},
                "u2": {"yv2": ["shot_frames/yv2/frame1.jpg"]},
                "u3": {"yv3": ["shot_frames/yv3/frame1.jpg"]},
            },
        )
        self._write_dataset_payload(
            "Tiktok",
            {
                "123.0": {"tv1": ["shot_frames/tv1/frame1.jpg"]},
                "u2": {"tv2": ["shot_frames/tv2/frame1.jpg"]},
                "u3": {
                    "tv3": ["shot_frames/tv3/frame1.jpg"],
                    "tv4": ["shot_frames/tv4/frame1.jpg"],
                },
            },
        )
        self._write_csv(
            [
                self._row("123", "yv1", "best_low.jpg", "2026-03-28T00:00:00Z"),
                self._row("123", "yv1", "best_high.jpg", "2026-03-29T00:00:00Z"),
                self._row("123", "tv1", "best_extra_high.jpg", "2026-03-28T01:00:00Z"),
                self._row("u2", "yv2", "initial.jpg", "2026-03-28T02:00:00Z"),
                self._row("u2", "tv2", "best_low.jpg", "2026-03-28T03:00:00Z"),
                self._row("u3", "yv3", "best_medium.jpg", "2026-03-28T04:00:00Z"),
                self._row("u3", "tv3", "best_low.jpg", "2026-03-28T05:00:00Z"),
                self._row("u3", "tv4", "best_high.jpg", "2026-03-28T06:00:00Z"),
            ]
        )

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def _write_dataset_payload(self, platform: str, payload: dict) -> None:
        platform_dir = self.dataset_root / platform
        (platform_dir / "vids").mkdir(parents=True, exist_ok=True)
        (platform_dir / "sampled_vids.json").write_text(json.dumps(payload, indent=2))
        (platform_dir / "video_captions.json").write_text("{}")

    def _write_csv(self, rows: list[dict[str, str]], path: Path | None = None) -> None:
        target = path or self.csv_path
        target.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(target, index=False)

    def _row(
        self,
        user_id: str,
        video_id: str,
        selected_thumbnail_1: str,
        timestamp: str,
        *,
        selected_thumbnail_2: str = "initial.jpg",
        selected_thumbnail_3: str = "PosterO.jpg",
    ) -> dict[str, str]:
        return {
            "user_id": user_id,
            "video_id": video_id,
            "selected_thumbnail_1": selected_thumbnail_1,
            "selected_thumbnail_2": selected_thumbnail_2,
            "selected_thumbnail_3": selected_thumbnail_3,
            "match_answer": "highly_consistent",
            "watch_duration_sec": "10",
            "video_duration_sec": "20",
            "watch_completion_pct": "50",
            "timestamp": timestamp,
        }

    def test_normalize_user_id_strips_only_numeric_dot_zero_ids(self) -> None:
        self.assertEqual(intensity_eval.normalize_user_id("123.0"), "123")
        self.assertEqual(intensity_eval.normalize_user_id("123.00"), "123")
        self.assertEqual(intensity_eval.normalize_user_id("u123.0"), "u123.0")
        self.assertEqual(intensity_eval.normalize_user_id("vadhim"), "vadhim")

    def test_intensity_from_thumbnail_name_returns_intensity_only_for_best_variants(self) -> None:
        self.assertEqual(intensity_eval.intensity_from_thumbnail_name("best_low.jpg"), "low")
        self.assertEqual(intensity_eval.intensity_from_thumbnail_name("best_extra_high.jpg"), "extra_high")
        self.assertIsNone(intensity_eval.intensity_from_thumbnail_name("best_ori.jpg"))
        self.assertIsNone(intensity_eval.intensity_from_thumbnail_name("shot0001_hecate.jpg"))
        self.assertIsNone(intensity_eval.intensity_from_thumbnail_name("initial.jpg"))

    def test_load_and_clean_module_b_results_keeps_latest_duplicate_and_assigns_platform(self) -> None:
        cleaned = intensity_eval.load_and_clean_module_b_results(self.csv_path, self.dataset_root)

        yv1_rows = cleaned[(cleaned["user_id_norm"] == "123") & (cleaned["video_id"] == "yv1")]
        self.assertEqual(len(yv1_rows), 1)
        self.assertEqual(yv1_rows.iloc[0]["selected_thumbnail_1"], "best_high.jpg")
        self.assertEqual(yv1_rows.iloc[0]["platform"], "Youtube")
        self.assertEqual(yv1_rows.iloc[0]["top1_intensity"], "high")

    def test_build_human_preference_table_supports_top2_vote_aggregation(self) -> None:
        csv_path = self.tmp_path / "output" / "moduleB_result" / "moduleB_top2_result.csv"
        self._write_csv(
            [
                self._row(
                    "123",
                    "yv1",
                    "initial.jpg",
                    "2026-03-28T00:00:00Z",
                    selected_thumbnail_2="best_low.jpg",
                ),
                self._row(
                    "123",
                    "tv1",
                    "best_high.jpg",
                    "2026-03-28T01:00:00Z",
                    selected_thumbnail_2="best_low.jpg",
                ),
            ],
            path=csv_path,
        )

        cleaned = intensity_eval.load_and_clean_module_b_results(csv_path, self.dataset_root)
        human = intensity_eval.build_human_preference_table(
            cleaned,
            cohort_users=["123"],
            human_top_k=2,
        )
        by_pair = {
            (row.user_id, row.platform): row
            for row in human.itertuples(index=False)
        }

        self.assertEqual(by_pair[("123", "Youtube")].human_vote_top_k, 2)
        self.assertEqual(by_pair[("123", "Youtube")].human_label, "low")
        self.assertEqual(by_pair[("123", "Youtube")].vote_distribution, {"low": 1})
        self.assertEqual(by_pair[("123", "Tiktok")].human_label, "low|high")
        self.assertEqual(by_pair[("123", "Tiktok")].human_label_options, ["low", "high"])

    def test_build_human_preference_table_excludes_non_intensity_votes_and_ties(self) -> None:
        cleaned = intensity_eval.load_and_clean_module_b_results(self.csv_path, self.dataset_root)

        human = intensity_eval.build_human_preference_table(cleaned, cohort_users=["123", "u2", "u3"])
        by_pair = {
            (row.user_id, row.platform): row
            for row in human.itertuples(index=False)
        }

        self.assertEqual(by_pair[("123", "Youtube")].human_label, "high")
        self.assertEqual(by_pair[("123", "Tiktok")].human_label, "extra_high")
        self.assertEqual(by_pair[("123", "Youtube")].human_vote_top_k, 2)
        self.assertEqual(by_pair[("u2", "Youtube")].human_excluded_reason, "no_intensity_votes")
        self.assertEqual(by_pair[("u3", "Tiktok")].human_label, "low|high")
        self.assertEqual(by_pair[("u3", "Tiktok")].human_label_options, ["low", "high"])
        self.assertTrue(by_pair[("u3", "Tiktok")].human_label_is_tied)
        self.assertTrue(pd.isna(by_pair[("u3", "Tiktok")].human_excluded_reason))
        self.assertEqual(by_pair[("u3", "Tiktok")].num_intensity_votes, 2)
        self.assertEqual(by_pair[("u3", "Tiktok")].vote_distribution, {"low": 1, "high": 1})

    def test_evaluate_userstudy_intensity_writes_summary_and_detail_outputs(self) -> None:
        def fake_predictor(
            dataset_root: Path,
            history_root: Path,
            reference_root: Path,
            artifacts_dir: Path,
            cohort_users: list[str],
            device: str,
            model: str,
            image_batch_size: int,
        ) -> pd.DataFrame:
            self.assertEqual(sorted(cohort_users), ["123", "u2", "u3"])
            return pd.DataFrame(
                [
                    {"user_id": "123", "platform": "Youtube", "predicted_label": "high", "prediction_excluded_reason": None},
                    {"user_id": "123", "platform": "Tiktok", "predicted_label": "medium", "prediction_excluded_reason": None},
                    {"user_id": "u2", "platform": "Youtube", "predicted_label": "high", "prediction_excluded_reason": None},
                    {"user_id": "u2", "platform": "Tiktok", "predicted_label": "low", "prediction_excluded_reason": None},
                    {"user_id": "u3", "platform": "Youtube", "predicted_label": "medium", "prediction_excluded_reason": None},
                    {"user_id": "u3", "platform": "Tiktok", "predicted_label": "high", "prediction_excluded_reason": None},
                ]
            )

        result = intensity_eval.evaluate_userstudy_intensity(
            csv_path=self.csv_path,
            dataset_root=self.dataset_root,
            history_root=self.history_root,
            reference_root=self.reference_root,
            artifacts_dir=self.artifacts_dir,
            output_dir=self.output_dir,
            predictor=fake_predictor,
        )

        summary = result["summary"]
        self.assertEqual(summary["cohort_user_count"], 3)
        self.assertEqual(summary["human_vote_top_k"], 2)
        self.assertEqual(summary["max_user_platform_pairs"], 6)
        self.assertEqual(summary["compared_pairs"], 5)
        self.assertEqual(summary["correct_pairs"], 4)
        self.assertAlmostEqual(summary["overall_accuracy"], 0.8)
        self.assertEqual(summary["per_platform"]["Youtube"]["accuracy"], 1.0)
        self.assertAlmostEqual(summary["per_platform"]["Tiktok"]["accuracy"], 2 / 3)
        self.assertEqual(summary["exclusion_counts"], {"no_intensity_votes": 1})
        self.assertEqual(summary["tied_human_vote_pairs_compared"], 1)

        detail = result["detail"].set_index(["user_id", "platform"])
        self.assertTrue(bool(detail.loc[("123", "Youtube"), "correct"]))
        self.assertEqual(detail.loc[("123", "Youtube"), "human_vote_top_k"], 2)
        self.assertFalse(bool(detail.loc[("123", "Tiktok"), "correct"]))
        self.assertEqual(detail.loc[("u2", "Youtube"), "excluded_reason"], "no_intensity_votes")
        self.assertTrue(bool(detail.loc[("u3", "Tiktok"), "correct"]))
        self.assertTrue(bool(detail.loc[("u3", "Tiktok"), "human_label_is_tied"]))
        self.assertEqual(detail.loc[("u3", "Tiktok"), "human_label"], "low|high")
        self.assertEqual(detail.loc[("u3", "Tiktok"), "human_label_options"], ["low", "high"])
        self.assertTrue(pd.isna(detail.loc[("u3", "Tiktok"), "excluded_reason"]))
        self.assertEqual(detail.loc[("123", "Youtube"), "num_rows_after_dedup"], 1)
        self.assertEqual(detail.loc[("u3", "Tiktok"), "vote_distribution"], {"low": 1, "high": 1})

        summary_path = result["paths"]["summary_json"]
        detail_path = result["paths"]["detail_csv"]
        self.assertTrue(summary_path.exists())
        self.assertTrue(detail_path.exists())

        written_summary = json.loads(summary_path.read_text())
        self.assertEqual(written_summary["correct_pairs"], 4)
        self.assertEqual(written_summary["tied_human_vote_pairs_compared"], 1)

        written_detail = pd.read_csv(detail_path).fillna("")
        self.assertEqual(
            sorted(written_detail.columns.tolist()),
            sorted(set(written_detail.columns) | set(intensity_eval.DETAIL_COLUMNS)),
        )
        self.assertIn('{"high": 1, "low": 1}', written_detail["vote_distribution"].tolist())
        self.assertIn('["low", "high"]', written_detail["human_label_options"].tolist())


class EvaluateUserStudyIntensityCliTests(unittest.TestCase):
    def test_parse_args_uses_repo_defaults(self) -> None:
        args = evaluate_userstudy_intensity_script.build_parser().parse_args([])

        self.assertEqual(args.csv_path, "output/moduleB_result/moduleB_original_result.csv")
        self.assertEqual(args.dataset_root, "imgs/UserStudy")
        self.assertEqual(args.history_root, "imgs/UserStudy_hisclick")
        self.assertEqual(args.reference_root, "imgs/thumbnail_ref")
        self.assertEqual(args.artifacts_dir, "artifacts/intensity_predictor")
        self.assertEqual(args.output_dir, "output/moduleB_result/intensity_eval")
        self.assertEqual(args.human_top_k, 2)


if __name__ == "__main__":
    unittest.main()
