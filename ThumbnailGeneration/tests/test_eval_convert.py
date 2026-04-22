import importlib.util
import tempfile
import unittest
from pathlib import Path


def _load_convert_module():
    script_path = Path(__file__).resolve().parents[1] / "eval" / "convert.py"
    spec = importlib.util.spec_from_file_location("eval_convert", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


eval_convert = _load_convert_module()


class ConvertPipelineSelectedTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def _write_file(self, path: Path, contents: str = "x") -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents)
        return path

    def test_convert_pipeline_selected_ignores_best_ori_and_uses_predicted_intensity(self) -> None:
        gt = {"u1": ["v1", "v2"]}
        exp_root = self.tmp_path / "output" / "VideoThumbnailGen_original_k1"

        self._write_file(
            exp_root / "Tiktok" / "u1" / "intensity_predictions.json",
            '{\n  "v1": "high",\n  "v2": "ori"\n}\n',
        )

        predicted = self._write_file(
            exp_root / "Tiktok" / "u1" / "v1" / "text_added" / "best_high.jpg",
            "predicted",
        )
        self._write_file(
            exp_root / "Tiktok" / "u1" / "v1" / "best_ori.jpg",
            "original",
        )
        self._write_file(
            exp_root / "Tiktok" / "u1" / "v2" / "best_ori.jpg",
            "original-only",
        )

        manifest = eval_convert.convert_pipeline_selected(
            gt=gt,
            exp_output_root=exp_root,
            platform="Tiktok",
            method_name="ablation_k1",
        )

        self.assertEqual(
            manifest,
            {
                "method": "ablation_k1",
                "predictions": {"u1/v1": str(predicted.resolve())},
            },
        )

    def test_convert_pipeline_selected_edited_uses_pre_text_image_edit_only(self) -> None:
        gt = {"u1": ["v1"]}
        exp_root = self.tmp_path / "output" / "VideoThumbnailGen_original"

        self._write_file(
            exp_root / "Youtube" / "u1" / "intensity_predictions.json",
            '{\n  "v1": "high"\n}\n',
        )
        self._write_file(
            exp_root / "Youtube" / "u1" / "v1" / "best_high.jpg",
            "root-final",
        )
        self._write_file(
            exp_root / "Youtube" / "u1" / "v1" / "text_added" / "best_high.jpg",
            "text-added-final",
        )
        edited = self._write_file(
            exp_root / "Youtube" / "u1" / "v1" / "image_edit" / "best_high.jpg",
            "pre-text",
        )

        manifest = eval_convert.convert_pipeline_selected(
            gt=gt,
            exp_output_root=exp_root,
            platform="Youtube",
            method_name="Ours-edited",
            selection_stage="edited",
        )

        self.assertEqual(
            manifest,
            {
                "method": "Ours-edited",
                "predictions": {"u1/v1": str(edited.resolve())},
            },
        )


class ConvertBaselineTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def _write_file(self, path: Path, contents: str = "x") -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents)
        return path

    def test_convert_hpcvtg_falls_back_to_user_specific_layout(self) -> None:
        baselines_dir = self.tmp_path / "imgs" / "baselines" / "UserStudy"
        source_dir = self.tmp_path / "imgs" / "UserStudy"
        self._write_file(
            baselines_dir / "hpcvtg_immersdata" / "u1" / "v1.jpg",
            "user-specific",
        )

        manifest = eval_convert.convert_hpcvtg(
            gt={"u1": ["v1"]},
            baselines_dir=baselines_dir,
            source_dir=source_dir,
        )

        self.assertEqual(
            manifest,
            {
                "method": "hpcvtg",
                "predictions": {
                    "u1/v1": str((baselines_dir / "hpcvtg_immersdata" / "u1" / "v1.jpg").resolve())
                },
            },
        )

    def test_convert_initial_uses_user_video_layout(self) -> None:
        baselines_dir = self.tmp_path / "imgs" / "baselines" / "UserStudy"
        source_dir = self.tmp_path / "imgs" / "UserStudy"
        initial_path = self._write_file(
            baselines_dir / "initial" / "u1" / "v1" / "initial.jpg",
            "initial-cover",
        )

        manifest = eval_convert.convert_initial(
            gt={"u1": ["v1"]},
            baselines_dir=baselines_dir,
            source_dir=source_dir,
        )

        self.assertEqual(
            manifest,
            {
                "method": "initial",
                "predictions": {"u1/v1": str(initial_path.resolve())},
            },
        )

    def test_convert_userstudy_youtube_uses_dataset_level_baselines(self) -> None:
        baselines_dir = self.tmp_path / "imgs" / "baselines" / "UserStudy"
        source_dir = self.tmp_path / "imgs" / "UserStudy" / "Youtube"
        gt = {"u1": {"vid1": ["shot_frames/vid1/shot_0001_test.jpg"]}}

        hecate_path = self._write_file(
            baselines_dir / "hecate_immersdata" / "vid1.jpg",
            "hecate",
        )
        frame_path = self._write_file(
            source_dir / "vids" / "vid1" / "shot_0001_test.jpg",
            "frame",
        )
        (baselines_dir / "klive_top3_immersdata_results.json").write_text(
            '{\n  "u1": {\n    "vid1": ["shot_frames/vid1/shot_0001_test.jpg"]\n  }\n}\n'
        )

        hecate_manifest = eval_convert.convert_hecate(
            gt=gt,
            baselines_dir=baselines_dir,
            source_dir=source_dir,
        )
        klive_manifest = eval_convert.convert_klive(
            gt=gt,
            baselines_dir=baselines_dir,
            source_dir=source_dir,
        )

        self.assertEqual(
            hecate_manifest,
            {
                "method": "hecate",
                "predictions": {"u1/vid1": str(hecate_path.resolve())},
            },
        )
        self.assertEqual(
            klive_manifest,
            {
                "method": "klive",
                "predictions": {"u1/vid1": str(frame_path.resolve())},
            },
        )


if __name__ == "__main__":
    unittest.main()
