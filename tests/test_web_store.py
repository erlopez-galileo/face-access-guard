import tempfile
import unittest
from pathlib import Path

from web_store import WebStore
from alerts import AlertManager
from config import Settings
import numpy as np


class WebStoreTests(unittest.TestCase):
    def test_create_user_rejects_duplicate_case_insensitive(self):
        with tempfile.TemporaryDirectory() as directory:
            store = WebStore(Path(directory) / "web.sqlite3")
            store.create_user("admin2", "clave-segura-123", "admin")
            with self.assertRaises(ValueError):
                store.create_user("Admin2", "otra-clave-123", "operator")

    def test_disabled_alert_manager_rejects_send(self):
        manager = AlertManager(Settings())
        manager.disable()
        frame = np.zeros((32, 32, 3), dtype=np.uint8)
        with self.assertRaisesRegex(RuntimeError, "detenido"):
            manager.send(frame, 0.75)
    def test_camera_and_event_persistence(self):
        with tempfile.TemporaryDirectory() as directory:
            store = WebStore(Path(directory) / "web.sqlite3")
            store.save_cameras((0, 2))
            cameras = store.list_cameras()
            self.assertEqual([camera["camera_index"] for camera in cameras], [0, 2])

            event = store.add_event(
                camera_index=2,
                event_type="unauthorized",
                status="detected",
                distance=0.82,
            )
            self.assertEqual(event["camera_index"], 2)
            self.assertEqual(store.list_events()[0]["event_type"], "unauthorized")

    def test_camera_enabled_persists(self):
        with tempfile.TemporaryDirectory() as directory:
            store = WebStore(Path(directory) / "web.sqlite3")
            store.save_cameras((0,))
            store.set_camera_enabled(0, False)
            camera = store.list_cameras()[0]
            self.assertEqual(camera["enabled"], 0)

    def test_password_and_session_management(self):
        with tempfile.TemporaryDirectory() as directory:
            store = WebStore(Path(directory) / "web.sqlite3")
            store.ensure_admin("admin", "admin")
            user = store.authenticate("admin", "admin")
            self.assertIsNotNone(user)
            token = store.create_session(user["id"])
            session = store.get_session(token)
            self.assertEqual(session["username"], "admin")
            store.delete_session(token)
            self.assertIsNone(store.get_session(token))

    def test_change_password_requires_current_password(self):
        with tempfile.TemporaryDirectory() as directory:
            store = WebStore(Path(directory) / "web.sqlite3")
            store.ensure_admin("admin", "clave-inicial")
            user = store.authenticate("admin", "clave-inicial")
            self.assertIsNotNone(user)
            self.assertFalse(store.change_password(user["id"], "incorrecta", "clave-nueva"))
            self.assertTrue(store.change_password(user["id"], "clave-inicial", "clave-nueva"))
            self.assertIsNone(store.authenticate("admin", "clave-inicial"))
            self.assertIsNotNone(store.authenticate("admin", "clave-nueva"))

    def test_unauthorized_detection_is_saved_to_audit_logs(self):
        with tempfile.TemporaryDirectory() as directory:
            store = WebStore(Path(directory) / "web.sqlite3")
            store.add_log(
                "warning",
                "unauthorized",
                "Persona no autorizada en cámara 2; distancia L2 0.845",
            )
            logs = store.list_logs()
            self.assertEqual(logs[0]["category"], "unauthorized")
            self.assertIn("cámara 2", logs[0]["message"])

    def test_audit_log_can_store_evidence_path_and_local_timestamp(self):
        with tempfile.TemporaryDirectory() as directory:
            store = WebStore(Path(directory) / "web.sqlite3")
            log = store.add_log(
                "warning",
                "unauthorized",
                "Persona no autorizada",
                evidence_path="/tmp/intruder.jpg",
            )
            self.assertEqual(log["evidence_path"], "/tmp/intruder.jpg")
            self.assertIn("T", log["created_at"])

    def test_profile_metadata_is_persisted(self):
        with tempfile.TemporaryDirectory() as directory:
            store = WebStore(Path(directory) / "web.sqlite3")
            store.save_profile_meta(
                "eddy",
                enrollment_method="camara",
                camera_index=2,
                threshold_l2=0.75,
                min_samples=24,
                blur_threshold=80.0,
            )
            meta = store.get_profile_meta("eddy")
            self.assertEqual(meta["enrollment_method"], "camara")
            self.assertEqual(meta["camera_index"], 2)
            store.delete_profile_meta("eddy")
            self.assertIsNone(store.get_profile_meta("eddy"))


    def test_list_events_respects_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            store = WebStore(Path(directory) / "web.sqlite3")
            for i in range(10):
                store.add_event(camera_index=0, event_type="unauthorized", status="detected")
            events = store.list_events(limit=3)
            self.assertEqual(len(events), 3)

    def test_list_logs_respects_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            store = WebStore(Path(directory) / "web.sqlite3")
            for i in range(10):
                store.add_log("info", "test", f"msg {i}")
            logs = store.list_logs(limit=4)
            self.assertEqual(len(logs), 4)

    def test_authenticate_fails_for_wrong_password(self):
        with tempfile.TemporaryDirectory() as directory:
            store = WebStore(Path(directory) / "web.sqlite3")
            store.ensure_admin("admin", "secreto-seguro")
            self.assertIsNone(store.authenticate("admin", "incorrecta"))
            self.assertIsNone(store.authenticate("noexiste", "secreto-seguro"))

    def test_expired_session_is_rejected(self):
        import time as _time
        with tempfile.TemporaryDirectory() as directory:
            store = WebStore(Path(directory) / "web.sqlite3")
            store.ensure_admin("admin", "secreto-seguro")
            user = store.authenticate("admin", "secreto-seguro")
            token = store.create_session(user["id"], ttl_seconds=-1)  # ya expirado
            self.assertIsNone(store.get_session(token))

    def test_local_timestamp_uses_tz_env(self):
        """local_timestamp devuelve un ISO-8601 con 'T' (formato de zona horaria)."""
        with tempfile.TemporaryDirectory() as directory:
            store = WebStore(Path(directory) / "web.sqlite3")
            ts = store.local_timestamp()
            self.assertIn("T", ts)


if __name__ == "__main__":
    unittest.main()
