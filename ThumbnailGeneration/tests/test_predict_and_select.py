import importlib.util
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path


def _load_predict_and_select_module():
    script_path = Path(__file__).resolve().parents[1] / "scripts" / "predict_and_select.py"
    spec = importlib.util.spec_from_file_location("predict_and_select", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


predict_and_select = _load_predict_and_select_module()


class PredictAndSelectCliTests(unittest.TestCase):
    def test_parse_args_accepts_offline_without_dataset_root(self) -> None:
        args = predict_and_select.parse_args(["--stage", "offline", "--exp-name", "VideoThumbnailGen_2303"])

        self.assertEqual(args.stage, "offline")
        self.assertIsNone(args.dataset_root)
        self.assertEqual(args.exp_name, "VideoThumbnailGen_2303")

    def test_parse_args_accepts_online_with_dataset_root(self) -> None:
        args = predict_and_select.parse_args(
            ["--stage", "online", "imgs/UserStudy", "--exp-name", "VideoThumbnailGen_2303"]
        )

        self.assertEqual(args.stage, "online")
        self.assertEqual(args.dataset_root, "imgs/UserStudy")
        self.assertEqual(args.exp_name, "VideoThumbnailGen_2303")

    def test_parse_args_requires_dataset_root_for_online(self) -> None:
        with self.assertRaises(SystemExit) as ctx:
            predict_and_select.parse_args(["--stage", "online", "--exp-name", "VideoThumbnailGen_2303"])

        self.assertEqual(ctx.exception.code, 2)

    def test_parse_args_accepts_intensity_ablation_with_required_flags(self) -> None:
        args = predict_and_select.parse_args(
            [
                "--stage",
                "intensity_ablation",
                "imgs/original_dataset",
                "--exp-name",
                "VideoThumbnailGen_original",
                "--platform",
                "Tiktok",
                "--ablation-manifest-dir",
                "eval/manifests/orignal_dataset/Tiktok/ablation/intensity_selection",
            ]
        )

        self.assertEqual(args.stage, "intensity_ablation")
        self.assertEqual(args.dataset_root, "imgs/original_dataset")
        self.assertEqual(args.exp_name, "VideoThumbnailGen_original")
        self.assertEqual(args.platform, "Tiktok")
        self.assertEqual(
            args.ablation_manifest_dir,
            Path("eval/manifests/orignal_dataset/Tiktok/ablation/intensity_selection"),
        )

    def test_parse_args_requires_platform_for_intensity_ablation(self) -> None:
        with self.assertRaises(SystemExit) as ctx:
            predict_and_select.parse_args(
                [
                    "--stage",
                    "intensity_ablation",
                    "imgs/original_dataset",
                    "--exp-name",
                    "VideoThumbnailGen_original",
                    "--ablation-manifest-dir",
                    "eval/manifests/orignal_dataset/Tiktok/ablation/intensity_selection",
                ]
            )

        self.assertEqual(ctx.exception.code, 2)

    def test_parse_args_requires_manifest_dir_for_intensity_ablation(self) -> None:
        with self.assertRaises(SystemExit) as ctx:
            predict_and_select.parse_args(
                [
                    "--stage",
                    "intensity_ablation",
                    "imgs/original_dataset",
                    "--exp-name",
                    "VideoThumbnailGen_original",
                    "--platform",
                    "Tiktok",
                ]
            )

        self.assertEqual(ctx.exception.code, 2)


class PredictAndSelectSelectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)
        self.exp_output_root = self.tmp_path / "output" / "VideoThumbnailGen_2303"
        self.prediction_output_root = self.tmp_path / "output" / "UserIntensityPrediction"

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def _write_candidate(self, relative_path: str, contents: bytes = b"img") -> Path:
        path = self.exp_output_root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(contents)
        return path

    def _write_best_text_added_candidate(self, relative_dir: str, intensity: str, contents: bytes = b"img") -> Path:
        cover_path = self._write_candidate(
            f"{relative_dir}/text_added/cover_{intensity}.jpg",
            contents,
        )
        best_path = self.exp_output_root / relative_dir / "text_added" / f"best_{intensity}.jpg"
        best_path.symlink_to(cover_path.name)
        return cover_path

    def test_resolve_selected_source_prefers_root_then_text_added_then_image_edit(self) -> None:
        root_path = self._write_candidate("Tiktok/u1/v1/best_high.jpg", b"root")
        text_added_path = self._write_candidate("Tiktok/u1/v1/text_added/best_high.jpg", b"text")
        image_edit_path = self._write_candidate("Tiktok/u1/v1/image_edit/best_high.jpg", b"edit")

        resolved = predict_and_select._resolve_selected_source(self.exp_output_root, "Tiktok", "u1", "v1", "high")
        self.assertEqual(resolved, root_path)

        root_path.unlink()
        resolved = predict_and_select._resolve_selected_source(self.exp_output_root, "Tiktok", "u1", "v1", "high")
        self.assertEqual(resolved, text_added_path)

        text_added_path.unlink()
        resolved = predict_and_select._resolve_selected_source(self.exp_output_root, "Tiktok", "u1", "v1", "high")
        self.assertEqual(resolved, image_edit_path)

    def test_resolve_selected_source_falls_back_to_userstudy_baseline(self) -> None:
        baseline_path = self.tmp_path / "imgs" / "UserStudy_baseline" / "b-ZH" / "u1" / "v1" / "best_high.jpg"
        baseline_path.parent.mkdir(parents=True, exist_ok=True)
        baseline_path.write_bytes(b"baseline")

        original_root = predict_and_select.USERSTUDY_BASELINE_ROOT
        predict_and_select.USERSTUDY_BASELINE_ROOT = self.tmp_path / "imgs" / "UserStudy_baseline"
        try:
            resolved = predict_and_select._resolve_selected_source(
                self.exp_output_root,
                "Tiktok",
                "u1",
                "v1",
                "high",
            )
        finally:
            predict_and_select.USERSTUDY_BASELINE_ROOT = original_root

        self.assertEqual(resolved, baseline_path)

    def test_select_for_platform_copies_images_and_writes_manifest(self) -> None:
        selected_source = self._write_candidate("Tiktok/u1/v1/text_added/best_high.jpg", b"selected")
        self._write_candidate("Tiktok/u2/v2/image_edit/best_low.jpg", b"unused")
        payload = {
            "users": {
                "u1": {
                    "predicted_intensity": "high",
                    "per_video": {"v1": "high"},
                },
                "u2": {
                    "per_video": {"v2": "low"},
                },
                "u3": {
                    "predicted_intensity": "medium",
                    "per_video": {"v3": "medium"},
                },
            }
        }

        predict_and_select._select_for_platform(
            payload=payload,
            dataset_name="UserStudy",
            platform="Tiktok",
            exp_output_root=self.exp_output_root,
            output_root=self.prediction_output_root,
        )

        selected_path = (
            self.prediction_output_root / "UserStudy" / "Tiktok" / "selected" / "u1" / "v1.jpg"
        )
        self.assertTrue(selected_path.exists())
        self.assertEqual(selected_path.read_bytes(), selected_source.read_bytes())

        manifest_path = self.prediction_output_root / "UserStudy" / "Tiktok" / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        self.assertEqual(manifest["method"], "user_intensity_userstudy_tiktok")
        self.assertEqual(manifest["predictions"], {"u1/v1": str(selected_path.resolve())})

    def test_resolve_manifest_predictions_uses_resolved_paths_and_skips_missing(self) -> None:
        resolved_target = self._write_best_text_added_candidate("Tiktok/u1/v1", "high", b"selected")
        users = {
            "u1": {
                "predicted_intensity": "high",
                "per_video": {
                    "v1": "high",
                    "v2": "high",
                },
            }
        }

        predictions, skipped = predict_and_select._resolve_manifest_predictions(
            users,
            "Tiktok",
            self.exp_output_root,
            log_prefix="[test]",
        )

        self.assertEqual(skipped, 1)
        self.assertEqual(predictions, {"u1/v1": resolved_target.resolve()})


class PredictAndSelectIntensityAblationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)
        self._cwd = Path.cwd()
        os.chdir(self.tmp_path)

        self.dataset_root = Path("imgs/original_dataset")
        self.platform_dir = self.dataset_root / "Tiktok"
        self.exp_name = "VideoThumbnailGen_original"
        self.exp_output_root = Path("output") / self.exp_name / "Tiktok"
        self.prediction_path = Path("output/UserIntensityPrediction/original_dataset/Tiktok/predictions.json")
        self.prototypes_path = Path("artifacts/intensity_predictor/Tiktok/prototypes.json")
        self.manifest_dir = Path("eval/manifests/orignal_dataset/Tiktok/ablation/intensity_selection")

    def tearDown(self) -> None:
        os.chdir(self._cwd)
        self._tmpdir.cleanup()

    def _write_json(self, path: Path, payload: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, indent=2))

    def _write_best_candidates(self, user_id: str, video_id: str) -> dict[str, Path]:
        resolved_paths: dict[str, Path] = {}
        text_added_dir = self.exp_output_root / user_id / video_id / "text_added"
        text_added_dir.mkdir(parents=True, exist_ok=True)
        for intensity in ("low", "medium", "high", "extra_high"):
            cover_path = text_added_dir / f"cover_{intensity}.jpg"
            cover_path.write_bytes(f"{user_id}-{video_id}-{intensity}".encode("ascii"))
            best_path = text_added_dir / f"best_{intensity}.jpg"
            best_path.symlink_to(cover_path.name)
            resolved_paths[intensity] = cover_path.resolve()
        return resolved_paths

    def test_build_ablation_users_repredicts_with_allowed_subset_not_truncation(self) -> None:
        users = {
            "u1": {
                "user_profile": [12.0, 0.0, 0.0, 0.0],
                "per_video": {"v1": "high"},
                "predicted_intensity": "high",
            }
        }
        prototypes = {
            "low": [0.0, 0.0, 0.0, 0.0],
            "medium": [100.0, 0.0, 0.0, 0.0],
            "high": [10.0, 0.0, 0.0, 0.0],
            "extra_high": [200.0, 0.0, 0.0, 0.0],
        }

        k2_users = predict_and_select._build_ablation_users(users, prototypes, ("low", "medium"))
        k3_users = predict_and_select._build_ablation_users(users, prototypes, ("low", "medium", "high"))

        self.assertEqual(k2_users["u1"]["predicted_intensity"], "low")
        self.assertEqual(k2_users["u1"]["per_video"], {"v1": "low"})
        self.assertEqual(k3_users["u1"]["predicted_intensity"], "high")
        self.assertEqual(k3_users["u1"]["per_video"], {"v1": "high"})

    def test_run_intensity_ablation_writes_expected_manifests(self) -> None:
        self._write_json(
            self.platform_dir / "sampled_vids.json",
            {
                "u1": {"v1": ["frame1.jpg"], "v2": ["frame2.jpg"]},
                "u2": {"v3": ["frame3.jpg"]},
            },
        )
        self._write_json(
            self.prediction_path,
            {
                "users": {
                    "u1": {
                        "user_profile": [12.0, 0.0, 0.0, 0.0],
                        "per_video": {"v1": "high", "v2": "high"},
                        "predicted_intensity": "high",
                    },
                    "u2": {
                        "user_profile": [150.0, 0.0, 0.0, 0.0],
                        "per_video": {"v3": "extra_high"},
                        "predicted_intensity": "extra_high",
                    },
                }
            },
        )
        self._write_json(
            self.prototypes_path,
            {
                "intensities": {
                    "low": [0.0, 0.0, 0.0, 0.0],
                    "medium": [70.0, 0.0, 0.0, 0.0],
                    "high": [10.0, 0.0, 0.0, 0.0],
                    "extra_high": [200.0, 0.0, 0.0, 0.0],
                }
            },
        )

        u1_v1 = self._write_best_candidates("u1", "v1")
        u1_v2 = self._write_best_candidates("u1", "v2")
        u2_v3 = self._write_best_candidates("u2", "v3")

        predict_and_select.run_intensity_ablation(
            self.dataset_root,
            self.exp_name,
            "Tiktok",
            self.manifest_dir,
        )

        manifests = {
            level: json.loads(
                (self.manifest_dir / f"VideoThumbnailGen_original_intensity_selection_k{level}.json").read_text()
            )
            for level in range(1, 5)
        }

        self.assertEqual(manifests[1]["method"], "VideoThumbnailGen_original_intensity_selection_k1")
        self.assertEqual(manifests[4]["method"], "VideoThumbnailGen_original_intensity_selection_k4")
        self.assertEqual(
            manifests[1]["predictions"],
            {
                "u1/v1": str(u1_v1["low"]),
                "u1/v2": str(u1_v2["low"]),
                "u2/v3": str(u2_v3["low"]),
            },
        )
        self.assertEqual(
            manifests[2]["predictions"],
            {
                "u1/v1": str(u1_v1["low"]),
                "u1/v2": str(u1_v2["low"]),
                "u2/v3": str(u2_v3["medium"]),
            },
        )
        self.assertEqual(
            manifests[3]["predictions"],
            {
                "u1/v1": str(u1_v1["high"]),
                "u1/v2": str(u1_v2["high"]),
                "u2/v3": str(u2_v3["medium"]),
            },
        )
        self.assertEqual(
            manifests[4]["predictions"],
            {
                "u1/v1": str(u1_v1["high"]),
                "u1/v2": str(u1_v2["high"]),
                "u2/v3": str(u2_v3["extra_high"]),
            },
        )


if __name__ == "__main__":
    unittest.main()
