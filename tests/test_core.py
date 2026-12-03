import tempfile
import unittest
from pathlib import Path

import numpy as np

from database import delete_profile, load_database, save_database
from main import IntruderEpisode, build_parser, embedding_is_diverse, match


class CoreTests(unittest.TestCase):
    def test_intruder_episode_alerts_once_until_it_clears(self):
        episode = IntruderEpisode()
        confirmed, _, _ = episode.update(True, 1.0, 3.0, 2.0)
        self.assertFalse(confirmed)
        confirmed, _, _ = episode.update(True, 4.0, 3.0, 2.0)
        self.assertTrue(confirmed)
        episode.alert_sent = True
        confirmed, _, _ = episode.update(True, 65.0, 3.0, 2.0)
        self.assertTrue(confirmed)
        self.assertTrue(episode.alert_sent)

    def test_intruder_episode_requires_grace_before_reset(self):
        episode = IntruderEpisode()
        episode.update(True, 1.0, 3.0, 2.0)
        _, _, state = episode.update(False, 2.0, 3.0, 2.0)
        self.assertIn("GRACIA", state)
        _, _, state = episode.update(False, 4.1, 3.0, 2.0)
        self.assertEqual(state, "NORMAL")
        self.assertFalse(episode.alert_sent)

    def test_cli_accepts_camera_after_subcommand(self):
        args = build_parser().parse_args(["monitor", "--camera", "2"])
        self.assertEqual(args.camera, 2)

    def test_cli_accepts_camera_before_subcommand(self):
        args = build_parser().parse_args(["--camera", "2", "monitor"])
        self.assertEqual(args.camera, 2)

    def test_enroll_accepts_camera(self):
        args = build_parser().parse_args([
            "enroll", "--employee", "eddy", "--camera", "2"
        ])
        self.assertEqual(args.camera, 2)

    def test_cli_accepts_multiple_cameras(self):
        args = build_parser().parse_args(["monitor", "--cameras", "0,2"])
        indexes = tuple(int(item) for item in args.cameras.split(","))
        self.assertEqual(indexes, (0, 2))

    def test_duplicate_embedding_distance_rejection(self):
        reference = np.zeros(512, dtype=np.float32)
        reference[0] = 1.0
        similar = reference.copy()
        self.assertFalse(embedding_is_diverse(similar, [reference], 0.08))

    def test_different_embedding_is_accepted(self):
        reference = np.zeros(512, dtype=np.float32)
        reference[0] = 1.0
        different = np.zeros(512, dtype=np.float32)
        different[1] = 1.0
        self.assertTrue(embedding_is_diverse(different, [reference], 0.08))

    def test_database_round_trip_normalizes_rows(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "embeddings.npz"
            source = {"eddy": np.ones((8, 512), dtype=np.float32)}
            save_database(path, source)
            loaded = load_database(path)
            self.assertEqual(loaded["eddy"].shape, (8, 512))
            self.assertTrue(np.allclose(np.linalg.norm(loaded["eddy"], axis=1), 1.0))

    def test_delete_profile_removes_only_selected_profile(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "embeddings.npz"
            source = {
                "eddy": np.ones((8, 512), dtype=np.float32),
                "ana": np.ones((4, 512), dtype=np.float32),
            }
            save_database(path, source)
            self.assertTrue(delete_profile(path, "eddy"))
            loaded = load_database(path)
            self.assertNotIn("eddy", loaded)
            self.assertIn("ana", loaded)

    def test_match_returns_authorized_name_under_threshold(self):
        reference = np.zeros(512, dtype=np.float32)
        reference[0] = 1.0
        database = {"eddy": reference.reshape(1, -1)}
        name, distance = match(reference, database, 0.75)
        self.assertEqual(name, "eddy")
        self.assertAlmostEqual(distance, 0.0)

    def test_match_rejects_embedding_over_threshold(self):
        reference = np.zeros(512, dtype=np.float32)
        reference[0] = 1.0
        different = np.zeros(512, dtype=np.float32)
        different[1] = 1.0
        name, distance = match(different, {"eddy": reference.reshape(1, -1)}, 0.75)
        self.assertIsNone(name)
        self.assertGreater(distance, 0.75)


    def test_match_uses_shared_recognition_module(self):
        """match() en main.py y recognition.match() deben devolver el mismo resultado."""
        from recognition import match as recognition_match
        reference = np.zeros(512, dtype=np.float32)
        reference[0] = 1.0
        database = {"eddy": reference.reshape(1, -1)}
        name1, dist1 = match(reference, database, 0.75)
        name2, dist2 = recognition_match(reference, database, 0.75)
        self.assertEqual(name1, name2)
        self.assertAlmostEqual(dist1, dist2)


if __name__ == "__main__":
    unittest.main()
