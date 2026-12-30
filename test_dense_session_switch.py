from unittest import TestCase
from unittest.mock import Mock

import dense_session_switch as s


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
