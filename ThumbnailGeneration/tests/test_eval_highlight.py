import importlib.util
import tempfile
import unittest
from pathlib import Path


def _load_highlight_module():
    script_path = Path(__file__).resolve().parents[1] / "eval" / "metrics" / "highlight.py"
    spec = importlib.util.spec_from_file_location("eval_highlight", script_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


eval_highlight = _load_highlight_module()


class HighlightLoaderTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmpdir.name)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def _write_file(self, path: Path, contents: str = "x") -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(contents)
        return path

    def test_load_highlight_frames_uses_initial_cover_for_initial_method(self) -> None:
        baselines_dir = self.tmp_path / "imgs" / "baselines" / "UserStudy"
        source_dir = self.tmp_path / "imgs" / "UserStudy" / "Tiktok"
        initial_path = self._write_file(
            baselines_dir / "initial" / "u1" / "v1" / "initial.jpg",
            "initial-cover",
        )

        frames = eval_highlight.load_highlight_frames(
            method="initial",
            gt={"u1": {"v1": ["shot_frames/v1/frame.jpg"]}},
            source_dir=source_dir,
            baselines_dir=baselines_dir,
            exp_output_root=self.tmp_path / "output",
        )

        self.assertEqual(frames, {"u1/v1": [str(initial_path.resolve())]})


if __name__ == "__main__":
    unittest.main()
