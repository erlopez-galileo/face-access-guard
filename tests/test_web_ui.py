import unittest
from pathlib import Path


class WebUITests(unittest.TestCase):
    def test_enrolled_profiles_container_is_in_enroll_view(self):
        html = (Path(__file__).resolve().parent.parent / "web" / "index.html").read_text(
            encoding="utf-8"
        )
        self.assertIn('id="enrolled-profiles"', html)
        self.assertIn("Usuarios enrolados", html)
        self.assertIn('id="enrolled-refresh"', html)

    def test_profile_loader_calls_profile_api(self):
        script = (Path(__file__).resolve().parent.parent / "web" / "app.js").read_text(
            encoding="utf-8"
        )
        self.assertIn("loadEnrolledProfiles", script)
        self.assertIn("/api/profiles", script)
        self.assertIn("profile-delete", script)

    def test_event_details_include_local_timestamp_and_evidence(self):
        script = (Path(__file__).resolve().parent.parent / "web" / "app.js").read_text(
            encoding="utf-8"
        )
        self.assertIn("America/Guatemala", script)
        self.assertIn("/api/evidence/", script)
        self.assertIn("formatTimestamp", script)

    def test_account_name_does_not_include_role(self):
        script = (Path(__file__).resolve().parent.parent / "web" / "app.js").read_text(
            encoding="utf-8"
        )
        account_line = 'document.getElementById("account-name").textContent = account.username'
        self.assertIn(account_line, script)

    def test_events_auto_refresh_is_configured(self):
        script = (Path(__file__).resolve().parent.parent / "web" / "app.js").read_text(
            encoding="utf-8"
        )
        self.assertIn("startEventsAutoRefresh", script)
        self.assertIn("setInterval(refreshDashboardData", script)
        self.assertIn("visibilitychange", script)


if __name__ == "__main__":
    unittest.main()
