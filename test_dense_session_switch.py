from unittest import TestCase
from unittest.mock import Mock

import dense_session_switch as s
from dense_session_report import response_changes


class Responses(TestCase):
    @staticmethod
    def doc(first, last):
        return {
            "rows": [
                {
                    "uid": i,
                    "domain": "order",
                    "correct": hit,
                    "length": n,
                    "pred": str(hit),
                }
                for i, (hit, n, _) in enumerate([first, last])
            ],
            "calls": [[1.0, [first[1:], last[1:]]], [1.0, [(32, "closed")]]],
        }

    def test_matched_gains_and_losses_exclude_game_actions(self):
        a = self.doc((True, 746, "limit"), (False, 31, "closed"))
        b = self.doc((False, 746, "limit"), (True, 37, "closed"))
        self.assertEqual(
            response_changes(a, b),
            {
                ("All", "All"): [2, 1, 1, 1, 1, 2, 1],
                ("limit", "limit"): [1, 1, 0, 0, 1, 1, 0],
                ("closed", "closed"): [1, 0, 1, 1, 0, 1, 1],
            },
        )

    def test_rejects_misalignment_and_corrupt_state(self):
        for attr, value in [("uid", 5), ("uid", 0), ("length", 91), ("domain", "rule")]:
            a = self.doc((True, 92, "closed"), (False, 31, "closed"))
            b = self.doc((True, 92, "closed"), (False, 31, "closed"))
            b["rows"][1][attr] = value
            with self.assertRaises(ValueError):
                response_changes(a, b)
        with self.assertRaises(ValueError):
            response_changes(a, self.doc((True, 92, "other"), (False, 31, "closed")))


class Session(TestCase):
    def test_requires_approved_contracts_and_echo(self):
        for tools in [(), *s.TOOLS.values()]:
            client = Mock()
            requested = [{"id": 0, "scale": float(bool(tools))}]
            client.request.return_value = {"generation_settings": {"lora": requested}}
            profile = s.session(client, tools)
            profile.request("/completion", {"prompt": [4]})
            self.assertEqual(client.request.call_args.args[1]["lora"], requested)
            self.assertEqual(profile.count, 1)
            client.request.return_value = {"generation_settings": {}}
            with self.assertRaises(ValueError):
                profile.request("/completion", {})
        for tools in (["peak_event"], ["unknown"], ["transfer_card", "gate_card"]):
            with self.assertRaises(ValueError):
                s.session(Mock(), tools)

    def test_tool_pass_echo_counts(self):
        cfg = {"tools": {}}
        data = {
            "reason": {"buffers": {}},
            "before": {
                j: {"rows": [{"actions": [0, 1]}], "seconds": 1.0, "count": 2}
                for j in s.TOOLS
            },
        }
        self.assertEqual(
            set(s.tool_doc(data, "before", cfg)["data"]), {"first", "second", "buffers"}
        )
        data["before"]["second"]["count"] = 1
        with self.assertRaises(ValueError):
            s.tool_doc(data, "before", cfg)

    def test_requires_off_and_on(self):
        self.assertEqual(len({s.job(k).marker for k in s.ORDER}), 3)
        for k in s.ORDER:
            self.assertEqual(s.job(k).requires, s.references(k)[2:])
