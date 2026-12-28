"""Check request-local scale verification and guidance controls without device access."""

import asyncio
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import contract_trial as c
import gate_guidance as g


class Contract(unittest.TestCase):
    def test_off_on_isolated_batch_and_rejected_overrides(self):
        base = Mock()
        plain, active = c.Session(base, ()), c.Session(base, c.TOOLS)
        body = {"prompt": [[1], [2]]}
        for endpoint, scale in ((plain, 0.0), (active, 1.0), (plain, 0.0)):
            expected = [{"id": 0, "scale": scale}]
            base.request.return_value = [
                {"generation_settings": {"lora": expected}}
            ] * 2
            endpoint.request("/completion", body)
            self.assertEqual(base.request.call_args.args[1]["lora"], expected)
            self.assertNotIn("lora", body)
        self.assertEqual((plain.count, active.count), (4, 2))
        base.request.return_value[-1] = {}
        self.assertRaises(ValueError, plain.request, "/completion", body)
        self.assertEqual(plain.count, 4)
        self.assertRaises(ValueError, active.request, "/completion", {"lora": []})
        self.assertRaises(ValueError, active.request, "/lora-adapters", {})
        self.assertRaises(ValueError, c.Session, base, ["gate_card"])

    def test_both_engines_use_same_profile_and_verify_global_state(self):
        live = c.live
        client, endpoint, adapter = Mock(), Mock(), Mock()
        events = []

        @contextmanager
        def profile(server):
            self.assertIs(server, client)
            events.append("start")
            yield endpoint
            events.append("end")

        with (
            patch.object(live, "server") as serve,
            patch.object(live, "checksum", return_value="ok"),
            patch.object(live, "verify_adapter") as verify,
            patch.object(live.pr, "check_template"),
            patch.object(live.pr, "Portable") as engine,
            patch.object(live.reserve, "generate", return_value=[]) as call,
        ):
            serve.return_value.__enter__.return_value = client
            plan = {"model": "ok", "adapter": "ok", "mode": "reserve", "role": "test"}
            with live.runner(
                plan,
                prompt_ids={},
                run_log=MagicMock(),
                model_path=Mock(),
                adapter=adapter,
                profile=profile,
            ) as batch:
                batch([])
            self.assertEqual(
                [a.args[0] for a in engine.call_args_list], [endpoint, endpoint]
            )
            self.assertEqual(verify.call_count, 2)
            self.assertEqual(events, ["start", "end"])
            call.assert_called_once()

    def test_guidance_only_changes_supplement_and_always_restores(self):
        for mode in g.g.t.MODE:
            original = "help" if mode == "deliberating" else ""
            engine = SimpleNamespace(mode=mode, advice=original)

            async def verify(active, requested, mode=mode, original=original):
                self.assertEqual(mode, requested)
                self.assertEqual(active.advice, "" if original else "help")
                raise RuntimeError("interrupted")

            with (
                patch.object(g.g.e, "guidance", return_value="help"),
                patch.object(g.g, "evaluate", verify),
            ):
                self.assertRaises(RuntimeError, asyncio.run, g.evaluate(engine, mode))
                self.assertEqual(engine.advice, original)
