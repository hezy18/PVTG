import tempfile
import unittest
from pathlib import Path

import pipeline
from modules import data


class LegacyInstructionCompatibilityTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_is_instruction_complete_accepts_legacy_three_frame_instruction_without_meta(self) -> None:
        instruction_dir = self.tmp_path / "instruction"
        instruction_dir.mkdir(parents=True, exist_ok=True)
        (instruction_dir / "1506.json").write_text("{}")

        self.assertTrue(pipeline.is_instruction_complete(instruction_dir, "1506", 3))
        self.assertFalse(pipeline.is_instruction_complete(instruction_dir, "1506", 1))


class RegisterProcessedVideosTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def _write_file(self, path: Path, contents: str = "x") -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents)

    def test_register_processed_videos_prefers_more_complete_source(self) -> None:
        sampled_vids = {"v1": [Path("f1.jpg"), Path("f2.jpg"), Path("f3.jpg")]}
        registry: dict[pipeline.VideoKey, Path] = {}

        incomplete_root = self.tmp_path / "u1"
        self._write_file(incomplete_root / "instruction" / "v1.json", "{}")

        complete_root = self.tmp_path / "u2"
        self._write_file(complete_root / "instruction" / "v1.json", "{}")
        image_edit_dir = complete_root / "v1" / "image_edit"
        self._write_file(image_edit_dir / "judge.json", "{}")
        for name in ("best_low.jpg", "best_medium.jpg", "best_high.jpg", "best_extra_high.jpg"):
            self._write_file(image_edit_dir / name)
        data.save_stage_meta(image_edit_dir, 3)

        pipeline.register_processed_videos(registry, sampled_vids, incomplete_root, 3)
        pipeline.register_processed_videos(registry, sampled_vids, complete_root, 3)

        self.assertEqual(registry[("v1", ("f1.jpg", "f2.jpg", "f3.jpg"))], complete_root)


class LegacyStageMetaCompatibilityTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def test_stage_meta_matches_accepts_legacy_non_empty_stage_dir_for_three_frames(self) -> None:
        stage_dir = self.tmp_path / "image_edit"
        stage_dir.mkdir(parents=True, exist_ok=True)
        (stage_dir / "judge.json").write_text("{}")

        self.assertTrue(data.stage_meta_matches(stage_dir, 3))
        self.assertFalse(data.stage_meta_matches(stage_dir, 1))


class PipelineCliDefaultsTests(unittest.TestCase):
    def test_parse_args_defaults_to_repo_level_inputs(self) -> None:
        args = pipeline.parse_args([])

        self.assertEqual(args.img_dir, str(pipeline.DEFAULT_IMG_DIR))
        self.assertIsNone(args.intensity_artifacts_dir)
        self.assertIsNone(args.intensity_history_root)
        self.assertIsNone(args.intensity_reference_root)
        self.assertTrue(args.reuse_diffusion_pipeline)

    def test_resolve_intensity_paths_uses_dataset_root_for_platform_path(self) -> None:
        artifacts_dir, history_root, reference_root = pipeline.resolve_intensity_paths(
            Path("imgs/original_dataset/Tiktok"),
            None,
            None,
            None,
        )

        self.assertEqual(artifacts_dir, pipeline.DEFAULT_INTENSITY_ARTIFACTS_DIR)
        self.assertEqual(history_root, Path("imgs/original_dataset_hisclick"))
        self.assertEqual(reference_root, pipeline.DEFAULT_INTENSITY_REFERENCE_ROOT)

    def test_resolve_intensity_paths_respects_explicit_overrides(self) -> None:
        artifacts_dir, history_root, reference_root = pipeline.resolve_intensity_paths(
            Path("imgs/UserStudy"),
            "custom/artifacts",
            "custom/history",
            "custom/reference",
        )

        self.assertEqual(artifacts_dir, Path("custom/artifacts"))
        self.assertEqual(history_root, Path("custom/history"))
        self.assertEqual(reference_root, Path("custom/reference"))


if __name__ == "__main__":
    unittest.main()
