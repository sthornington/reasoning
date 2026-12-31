import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import dense_route_autonomy as a


class Autonomy(unittest.TestCase):
    def test_backend(self):
        with patch.dict(os.environ, {"LD_LIBRARY_PATH": "/other"}):
            with self.assertRaises(RuntimeError), a.backend(a.TEST):
                self.assertEqual(
                    os.environ["LD_LIBRARY_PATH"],
                    str(a.cuda.ROOT.resolve()) + ":/other",
                )
                raise RuntimeError
            with a.backend(a.RESET):
                self.assertEqual(os.environ["LD_LIBRARY_PATH"], "/other")
            os.environ.pop("LD_LIBRARY_PATH")
            with a.backend(a.TEST):
                self.assertEqual(
                    os.environ["LD_LIBRARY_PATH"], str(a.cuda.ROOT.resolve())
                )
            self.assertNotIn("LD_LIBRARY_PATH", os.environ)

    def test_rollback(self):
        def doc(x):
            return {"data": {"first": {"rows": [0]}, "second": {"rows": [x]}}}

        with TemporaryDirectory() as tmp:
            log = Path(tmp) / "server.log"
            log.write_text("hello")
            self.assertEqual(a.verify_backend(log, a.RESET, doc(1), doc(1)), (0, 0))
            with self.assertRaises(ValueError):
                a.verify_backend(log, a.RESET, doc(1), doc(2))
            with self.assertRaises(ValueError):
                a.verify_backend(log, a.TEST, doc(1), doc(1))
            log.write_text("".join(a.cuda.TAGS + k + "\n" for k in a.cuda.e.SITES))
            with self.assertRaises(ValueError):
                a.verify_backend(log, a.RESET, doc(1), doc(1))
            self.assertEqual(a.verify_backend(log, a.TEST, doc(1), doc(2)), [1, 1])

    def test_jobs(self):
        jobs = list(a.jobs())
        self.assertEqual(len({x.marker for x in jobs}), 8)
        for job in jobs:
            w, m, mode = job.command[-3:]
            self.assertIn(a.g.marker(w), job.requires)
            self.assertIn(a.prior(w, m), job.requires)
            self.assertNotEqual(job.marker, a.prior(w, m))
            self.assertEqual(a.adapter(m), a.u.RESTORE if m == a.j.JOINT else a.u.PACK)
            if mode == a.RESET:
                for label in a.ARMS:
                    self.assertIn(a.marker(w, label, a.TEST), job.requires)
        with self.assertRaises(ValueError):
            a.marker(a.j.NARROW, "bad", a.TEST)
