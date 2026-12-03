import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from config import Settings
from web_store import WebStore
from web_worker import WebCameraWorker


class _FakeCapture:
    def __init__(self) -> None:
        self.released = False

    def read(self):
        frame = np.zeros((32, 32, 3), dtype=np.uint8)
        return True, frame

    def release(self) -> None:
        self.released = True


class _FakePipeline:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    def detect(self, frame):
        return []


class WebCameraWorkerTests(unittest.TestCase):
    def _make_worker(self, tmp_dir: str, camera_indexes=(0, 2)):
        base = Path(tmp_dir)
        settings = Settings(base_dir=base, camera_index=camera_indexes[0], camera_indexes=camera_indexes)
        store = WebStore(base / "database" / "web.sqlite3")
        store.save_cameras(camera_indexes)
        return settings, store, WebCameraWorker(settings, store)

    def test_worker_stays_running_when_all_cameras_disabled(self):
        fake_module = types.SimpleNamespace(FacePipeline=_FakePipeline)
        with tempfile.TemporaryDirectory() as tmp_dir, patch.dict(sys.modules, {"face_pipeline": fake_module}):
            _, store, worker = self._make_worker(tmp_dir)
            store.set_camera_enabled(0, False)
            store.set_camera_enabled(2, False)

            worker.start()
            try:
                time.sleep(0.25)
                self.assertTrue(worker.is_running())
                statuses = {item["camera_index"]: item["status"] for item in worker.get_status()}
                self.assertEqual(statuses[0], "desactivada")
                self.assertEqual(statuses[2], "desactivada")
            finally:
                worker.stop()
            self.assertFalse(worker.is_running())

    def test_worker_stays_running_when_all_cameras_fail_to_open(self):
        fake_module = types.SimpleNamespace(FacePipeline=_FakePipeline)
        with tempfile.TemporaryDirectory() as tmp_dir, \
                patch.dict(sys.modules, {"face_pipeline": fake_module}), \
                patch("web_worker.open_camera", side_effect=RuntimeError("no camera")):
            _, _, worker = self._make_worker(tmp_dir)
            worker.start()
            try:
                time.sleep(0.25)
                self.assertTrue(worker.is_running())
                statuses = {item["camera_index"]: item["status"] for item in worker.get_status()}
                self.assertEqual(statuses[0], "error")
                self.assertEqual(statuses[2], "error")
            finally:
                worker.stop()

    def test_enable_camera_while_running_starts_capture(self):
        fake_module = types.SimpleNamespace(FacePipeline=_FakePipeline)
        fake_capture = _FakeCapture()
        with tempfile.TemporaryDirectory() as tmp_dir, \
                patch.dict(sys.modules, {"face_pipeline": fake_module}), \
                patch("web_worker.open_camera", return_value=fake_capture):
            _, store, worker = self._make_worker(tmp_dir, camera_indexes=(0,))
            store.set_camera_enabled(0, False)
            worker.start()
            try:
                time.sleep(0.2)
                self.assertTrue(worker.is_running())
                self.assertTrue(worker.set_camera_enabled(0, True))
                time.sleep(0.25)
                self.assertIsNotNone(worker.get_jpeg(0))
                status = worker.get_status()[0]["status"]
                self.assertEqual(status, "activa")
            finally:
                worker.stop()
            self.assertTrue(fake_capture.released)


if __name__ == "__main__":
    unittest.main()
