import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from urllib.error import URLError


def _load_script_module():
    script_path = (
        Path(__file__).resolve().parents[1]
        / "scripts"
        / "convert_youtube_hisclick_to_tiktok_format.py"
    )
    spec = importlib.util.spec_from_file_location(
        "convert_youtube_hisclick_to_tiktok_format",
        script_path,
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


convert = _load_script_module()


class ConvertYoutubeHisclickTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self._tmpdir.name) / "Youtube"
        self.root.mkdir(parents=True)

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def _write_inputs(self, history: dict[str, list[str]], urls: dict[str, str]) -> None:
        (self.root / convert.JSON_HISTORY_FILENAME).write_text(json.dumps(history, indent=2))
        (self.root / convert.JSON_URL_FILENAME).write_text(json.dumps(urls, indent=2))

    def test_target_thumbnail_path_uses_tiktok_style_name(self) -> None:
        path = convert.target_thumbnail_path(self.root, "2083", "pZebQvzwMng")
        self.assertEqual(path, self.root / "2083" / "pZebQvzwMng_shot0000.jpg")

    def test_build_thumbnail_candidates_prioritizes_preferred_url(self) -> None:
        preferred = "https://i.ytimg.com/vi/video123/hqdefault.jpg"
        candidates = convert.build_thumbnail_candidates("video123", preferred)

        self.assertEqual(candidates[0], preferred)
        self.assertEqual(
            candidates[1:5],
            [
                "https://i.ytimg.com/vi/video123/maxresdefault.jpg",
                "https://i.ytimg.com/vi/video123/sddefault.jpg",
                "https://i.ytimg.com/vi/video123/hq720.jpg",
                "https://i.ytimg.com/vi/video123/mqdefault.jpg",
            ],
        )
        self.assertEqual(candidates[-1], "https://i.ytimg.com/vi/video123/default.jpg")

    def test_run_conversion_reuses_existing_file_without_redownloading(self) -> None:
        self._write_inputs(
            history={"user_a": ["shared"], "user_b": ["shared"]},
            urls={},
        )
        existing = convert.target_thumbnail_path(self.root, "user_a", "shared")
        existing.parent.mkdir(parents=True)
        existing.write_bytes(b"cached-image")

        def downloader(url: str, timeout: float) -> bytes:
            raise AssertionError(f"downloader should not be called: {url} {timeout}")

        result = convert.run_conversion(self.root, workers=1, downloader=downloader)

        self.assertTrue(result.ok)
        self.assertEqual(result.downloaded_videos, 0)
        self.assertEqual(result.reused_existing_videos, 1)
        self.assertEqual(result.skipped_pairs, 1)
        self.assertEqual(result.copied_pairs, 1)
        self.assertEqual(
            convert.target_thumbnail_path(self.root, "user_b", "shared").read_bytes(),
            b"cached-image",
        )

    def test_run_conversion_force_overwrites_existing_files(self) -> None:
        self._write_inputs(
            history={"user_a": ["video_1"]},
            urls={"video_1": "https://preferred/video_1.jpg"},
        )
        existing = convert.target_thumbnail_path(self.root, "user_a", "video_1")
        existing.parent.mkdir(parents=True)
        existing.write_bytes(b"old-bytes")

        calls: list[str] = []

        def downloader(url: str, timeout: float) -> bytes:
            calls.append(url)
            if url == "https://preferred/video_1.jpg":
                return b"new-bytes"
            raise URLError("unexpected fallback")

        result = convert.run_conversion(self.root, workers=1, force=True, downloader=downloader)

        self.assertTrue(result.ok)
        self.assertEqual(result.downloaded_videos, 1)
        self.assertEqual(existing.read_bytes(), b"new-bytes")
        self.assertEqual(calls, ["https://preferred/video_1.jpg"])

    def test_run_conversion_end_to_end_with_fallbacks_and_failures(self) -> None:
        self._write_inputs(
            history={
                "user_a": ["shared_video", "missing_url_video", "always_fail_video"],
                "user_b": ["shared_video"],
            },
            urls={
                "shared_video": "https://preferred/shared_video.jpg",
                "always_fail_video": "https://preferred/always_fail_video.jpg",
            },
        )
        calls: list[str] = []

        def downloader(url: str, timeout: float) -> bytes:
            calls.append(url)
            if url == "https://preferred/shared_video.jpg":
                return b"shared-bytes"
            if url == "https://i.ytimg.com/vi/missing_url_video/hqdefault.jpg":
                return b"fallback-bytes"
            raise URLError("not found")

        result = convert.run_conversion(self.root, workers=1, downloader=downloader)

        self.assertFalse(result.ok)
        self.assertEqual(result.total_pairs, 4)
        self.assertEqual(result.downloaded_videos, 2)
        self.assertEqual(result.copied_pairs, 3)
        self.assertEqual(result.failed_videos.keys(), {"always_fail_video"})
        self.assertEqual(len(result.failed_destinations), 1)
        self.assertTrue((self.root / convert.JSON_HISTORY_FILENAME).exists())
        self.assertTrue((self.root / convert.JSON_URL_FILENAME).exists())
        self.assertEqual(
            convert.target_thumbnail_path(self.root, "user_a", "shared_video").read_bytes(),
            b"shared-bytes",
        )
        self.assertEqual(
            convert.target_thumbnail_path(self.root, "user_b", "shared_video").read_bytes(),
            b"shared-bytes",
        )
        self.assertEqual(
            convert.target_thumbnail_path(self.root, "user_a", "missing_url_video").read_bytes(),
            b"fallback-bytes",
        )
        self.assertFalse(
            convert.target_thumbnail_path(self.root, "user_a", "always_fail_video").exists()
        )
        self.assertEqual(calls.count("https://preferred/shared_video.jpg"), 1)
        self.assertIn(
            "https://i.ytimg.com/vi/missing_url_video/hqdefault.jpg",
            calls,
        )
        self.assertEqual(
            calls[:5],
            [
                "https://preferred/always_fail_video.jpg",
                "https://i.ytimg.com/vi/always_fail_video/maxresdefault.jpg",
                "https://i.ytimg.com/vi/always_fail_video/sddefault.jpg",
                "https://i.ytimg.com/vi/always_fail_video/hq720.jpg",
                "https://i.ytimg.com/vi/always_fail_video/hqdefault.jpg",
            ],
        )


if __name__ == "__main__":
    unittest.main()
