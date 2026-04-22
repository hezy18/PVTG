import json
import tempfile
import unittest
from pathlib import Path

from modules.data import (
    SampledFrameResolutionError,
    cleaned_frame_names,
    generate_random_sampled_vids_payload,
    load_cleaned_frames,
    load_sampled_vids,
    load_sampled_vids_by_user,
)


class SampledFrameResolutionTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmpdir = tempfile.TemporaryDirectory()
        self.dataset_dir = Path(self._tmpdir.name) / "Dataset"
        (self.dataset_dir / "vids").mkdir(parents=True)
        (self.dataset_dir / "video_captions.json").write_text("{}")

    def tearDown(self) -> None:
        self._tmpdir.cleanup()

    def _write_sampled_vids(self, payload: dict, filename: str = "sampled_vids.json") -> None:
        (self.dataset_dir / filename).write_text(json.dumps(payload, indent=2))

    def _write_frame(self, video_id: str, filename: str, contents: bytes = b"frame") -> Path:
        video_dir = self.dataset_dir / "vids" / video_id
        video_dir.mkdir(parents=True, exist_ok=True)
        path = video_dir / filename
        path.write_bytes(contents)
        return path

    def test_load_sampled_vids_resolves_exact_filename(self) -> None:
        frame_path = self._write_frame("video_a", "shot_0001_frame_1.0_10.jpg")
        self._write_sampled_vids({"video_a": ["shot_frames/video_a/shot_0001_frame_1.0_10.jpg"]})

        sampled = load_sampled_vids(self.dataset_dir)

        self.assertEqual(sampled["video_a"], [frame_path])

    def test_load_sampled_vids_falls_back_to_unique_shot_prefix_match(self) -> None:
        frame_path = self._write_frame("video_a", "shot_0001_frame_2.0_10.jpg")
        self._write_sampled_vids({"video_a": ["shot_frames/video_a/shot_0001_frame_0.5_10.jpg"]})

        sampled = load_sampled_vids(self.dataset_dir)

        self.assertEqual(sampled["video_a"], [frame_path])

    def test_load_sampled_vids_ignores_sidecar_files_during_fallback(self) -> None:
        self._write_frame("video_a", "._shot_0001_frame_2.0_10.jpg")
        self._write_sampled_vids({"video_a": ["shot_frames/video_a/shot_0001_frame_0.5_10.jpg"]})

        with self.assertRaises(SampledFrameResolutionError) as ctx:
            load_sampled_vids(self.dataset_dir)

        self.assertEqual(ctx.exception.candidates, [])

    def test_load_sampled_vids_raises_when_no_candidate_exists(self) -> None:
        self._write_sampled_vids({"video_a": ["shot_frames/video_a/shot_0001_frame_0.5_10.jpg"]})

        with self.assertRaises(SampledFrameResolutionError) as ctx:
            load_sampled_vids(self.dataset_dir)

        self.assertEqual(ctx.exception.video_id, "video_a")
        self.assertEqual(ctx.exception.raw_frame_path, "shot_frames/video_a/shot_0001_frame_0.5_10.jpg")
        self.assertEqual(ctx.exception.candidates, [])

    def test_load_sampled_vids_raises_when_fallback_is_ambiguous(self) -> None:
        self._write_frame("video_a", "shot_0001_frame_1.0_10.jpg")
        self._write_frame("video_a", "shot_0001_frame_2.0_10.jpg")
        self._write_sampled_vids({"video_a": ["shot_frames/video_a/shot_0001_frame_0.5_10.jpg"]})

        with self.assertRaises(SampledFrameResolutionError) as ctx:
            load_sampled_vids(self.dataset_dir)

        self.assertEqual(len(ctx.exception.candidates), 2)

    def test_load_sampled_vids_by_user_preserves_user_groups(self) -> None:
        user_a_frame = self._write_frame("video_a", "shot_0001_frame_1.0_10.jpg")
        user_b_frame = self._write_frame("video_b", "shot_0002_frame_4.0_10.jpg")
        self._write_sampled_vids(
            {
                "user_a": {"video_a": ["shot_frames/video_a/shot_0001_frame_1.0_10.jpg"]},
                "user_b": {"video_b": ["shot_frames/video_b/shot_0002_frame_4.0_10.jpg"]},
            }
        )

        sampled = load_sampled_vids_by_user(self.dataset_dir)

        self.assertEqual(sampled["user_a"]["video_a"], [user_a_frame])
        self.assertEqual(sampled["user_b"]["video_b"], [user_b_frame])

    def test_load_sampled_vids_supports_custom_filename(self) -> None:
        frame_path = self._write_frame("video_a", "shot_0001_frame_1.0_10.jpg")
        self._write_sampled_vids(
            {"user_a": {"video_a": ["shot_frames/video_a/shot_0001_frame_1.0_10.jpg"]}},
            filename="rand_samples_vids.json",
        )

        sampled = load_sampled_vids(
            self.dataset_dir,
            sampled_filename="rand_samples_vids.json",
        )
        sampled_by_user = load_sampled_vids_by_user(
            self.dataset_dir,
            sampled_filename="rand_samples_vids.json",
        )

        self.assertEqual(sampled["video_a"], [frame_path])
        self.assertEqual(sampled_by_user["user_a"]["video_a"], [frame_path])

    def test_load_sampled_vids_user_grouped_last_user_wins_duplicate_video_ids(self) -> None:
        first_frame = self._write_frame("video_a", "shot_0001_frame_1.0_10.jpg")
        second_frame = self._write_frame("video_a", "shot_0002_frame_1.0_10.jpg")
        self._write_sampled_vids(
            {
                "user_a": {"video_a": ["shot_frames/video_a/shot_0001_frame_1.0_10.jpg"]},
                "user_b": {"video_a": ["shot_frames/video_a/shot_0002_frame_1.0_10.jpg"]},
            }
        )

        sampled = load_sampled_vids(self.dataset_dir)

        self.assertNotEqual(sampled["video_a"], [first_frame])
        self.assertEqual(sampled["video_a"], [second_frame])

    def test_generate_random_sampled_vids_payload_selects_three_jpgs_and_reuses_duplicate_videos(self) -> None:
        video_a_names = [f"shot_{idx:04d}_frame_1.0_10.jpg" for idx in range(5)]
        video_b_names = [f"shot_{idx:04d}_frame_2.0_10.jpg" for idx in range(4)]
        for name in video_a_names:
            self._write_frame("video_a", name)
        for name in video_b_names:
            self._write_frame("video_b", name)
        self._write_frame("video_a", "._shot_9999_frame_1.0_10.jpg")
        (self.dataset_dir / "vids" / "video_a" / "shots_metadata_1.0_10.json").write_text("{}")

        payload = generate_random_sampled_vids_payload(
            {
                "user_a": {"video_a": ["unused"]},
                "user_b": {"video_a": ["unused"], "video_b": ["unused"]},
            },
            self.dataset_dir / "vids",
            frames_per_video=3,
            seed=42,
        )

        self.assertEqual(set(payload), {"user_a", "user_b"})
        self.assertEqual(len(payload["user_a"]["video_a"]), 3)
        self.assertEqual(len(payload["user_b"]["video_a"]), 3)
        self.assertEqual(len(payload["user_b"]["video_b"]), 3)
        self.assertEqual(payload["user_a"]["video_a"], payload["user_b"]["video_a"])
        self.assertEqual(
            payload,
            generate_random_sampled_vids_payload(
                {
                    "user_a": {"video_a": ["unused"]},
                    "user_b": {"video_a": ["unused"], "video_b": ["unused"]},
                },
                self.dataset_dir / "vids",
                frames_per_video=3,
                seed=42,
            ),
        )
        for frame_path in payload["user_a"]["video_a"] + payload["user_b"]["video_b"]:
            self.assertTrue(frame_path.endswith(".jpg"))
            self.assertNotIn("._", frame_path)
            self.assertNotIn("metadata", frame_path)

    def test_cleaned_frame_names_returns_requested_best_names(self) -> None:
        self.assertEqual(
            cleaned_frame_names(5),
            ["best_1.jpg", "best_2.jpg", "best_3.jpg", "best_4.jpg", "best_5.jpg"],
        )

        with self.assertRaises(ValueError):
            cleaned_frame_names(0)

    def test_load_cleaned_frames_requires_all_requested_frames(self) -> None:
        exp_root = Path(self._tmpdir.name) / "output"
        video_a_dir = exp_root / "video_a" / "text_removed"
        video_b_dir = exp_root / "video_b" / "text_removed"
        video_a_dir.mkdir(parents=True)
        video_b_dir.mkdir(parents=True)

        for name in cleaned_frame_names(5):
            (video_a_dir / name).write_bytes(b"a")
        for name in cleaned_frame_names(3):
            (video_b_dir / name).write_bytes(b"b")

        cleaned_three = load_cleaned_frames(exp_root, 3)
        cleaned_five = load_cleaned_frames(exp_root, 5)

        self.assertEqual(sorted(cleaned_three), ["video_a", "video_b"])
        self.assertEqual(sorted(cleaned_five), ["video_a"])
        self.assertEqual(len(cleaned_five["video_a"]), 5)


if __name__ == "__main__":
    unittest.main()
