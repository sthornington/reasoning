import unittest
from types import SimpleNamespace
from unittest.mock import patch

import dense_three_evidence_worker as worker


class TestSessionGuard(unittest.TestCase):
    def test_preserves_requests_and_checks_each_cuda_start(self):
        calls = []

        class Engine:
            def generate(self, requests, limit):
                calls.append((requests, limit))
                return requests

        z = SimpleNamespace(Engine=Engine)
        with patch.object(
            worker, "prepare_student", side_effect=lambda args: calls.append(args)
        ):
            worker.guard(z)
            for k in range(2):
                self.assertEqual(z.Engine().generate([k], 24), [k])
        check = [worker.tools.SCRIPT.name]
        self.assertEqual(calls, [check, ([0], 24), check, ([1], 24)])

    def test_only_changed_command_is_the_launcher(self):
        for c in worker.tools.fit.cap.CUTS:
            for old, new in zip(worker.tools.jobs(c), worker.jobs(c), strict=True):
                self.assertEqual(
                    (old.key, old.marker, old.requires),
                    (new.key, new.marker, new.requires),
                )
                self.assertEqual(old.command[:-3], new.command[:-3])
                self.assertEqual(old.command[-2:], new.command[-2:])
                self.assertEqual(new.command[-3], "dense_three_evidence_worker.py")
