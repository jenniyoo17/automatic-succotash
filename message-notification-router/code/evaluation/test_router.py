import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from code.context_builder import ContextBuilder
from code.router_engine import NotificationRouter


class RouterTests(unittest.TestCase):
    def setUp(self):
        dataset_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "dataset"))
        self.cb = ContextBuilder(dataset_dir)
        self.router = NotificationRouter(self.cb)

    def test_operational_incident_alerts_are_notified(self):
        row = {
            "message_id": "t_alert",
            "user_id": "u_011",
            "conversation_type": "group",
            "group_id": "group_002",
            "business_id": None,
            "sender_user_id": "u_043",
            "created_at": "2026-08-01 12:00",
            "message_text": "Please join the incident bridge now; payments are failing for live users.",
            "media_type": "",
            "media_id": "",
            "forwarded_count": 0,
        }

        pred = self.router.route_message(row, row["message_text"])

        self.assertEqual(pred["action"], "notify")
        self.assertEqual(pred["message_type"], "urgent")


if __name__ == "__main__":
    unittest.main()
