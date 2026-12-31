"""Exercise the exchange, reversal and measurement protocol without local files."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import dense_scale_exchange_report as report

trial, d = report.trial, report.d


class ExchangeTest(TestCase):
    def test_masks(self):
        masks = [
            {
                "keep": {
                    d.LEFT: list(range(19)),
                    d.RIGHT: list(range(1, 20)) if i in d.SITES else list(range(19)),
                }
            }
            for i in range(23)
        ]
        self.assertEqual(d.changes(masks), {k: (0, 19) for k in d.SITES})
        for bad in (
            list(range(19)),
            list(range(2, 21)),
            list(range(20)),
            list(reversed(range(1, 20))),
            [1] * 19,
            [*range(1, 19), 33],
        ):
            masks[1]["keep"][d.RIGHT] = bad
            self.assertRaises(ValueError, d.changes, masks)

    def test_exchange(self):
        import numpy as np

        base = np.arange(108, dtype="u1")
        donor = base + 100
        spans = [(3, 7), (19, 90), (91, 108)]
        with TemporaryDirectory() as root:
            target = Path(root) / "swapped"
            sha = d.write_one(target, base, donor, spans)
            expected = base.copy()
            for a, b in spans:
                expected[a:b] = donor[a:b]
            self.assertEqual(target.read_bytes(), expected.tobytes())
            self.assertEqual(sha, d.write_one(target, base, donor, spans))
            inverse = Path(root) / "inverse"
            d.write_one(inverse, expected, base, spans)
            self.assertEqual(inverse.read_bytes(), base.tobytes())
            for i in (1, 3, 90, 107):
                broken = expected.copy()
                broken[i] ^= 1
                target.write_bytes(broken.tobytes())
                self.assertRaises(ValueError, d.write_one, target, base, donor, spans)
            for bad in ([(1, 5), (4, 8)], [(1, 109)], [(2, 2)]):
                self.assertRaises(ValueError, d.verify_bytes, base, base, bad)
            self.assertRaises(ValueError, d.verify_bytes, base, base[:-1], [])

    def test_cost(self):
        sizes = {"parameters": 2278835968, "bytes": 1097882240}
        parents = {m: dict(sizes, model=m, adapter=m) for m in (d.LEFT, d.RIGHT)}
        refs = {
            m: dict(sizes, model=m, adapter=b if k in d.ADAPTED else a)
            for m, (k, a, b) in d.CHOICES.items()
        }
        with (
            TemporaryDirectory() as root,
            patch.object(d, "config", return_value={}),
            patch.object(d.j.c, "load", return_value={"refs": refs}),
            patch.object(d.parent, "checked", return_value={"refs": parents}),
            patch.object(d, "ROOT", Path(root)),
        ):
            for m in d.ARMS:
                model, adapter = d.files(m)
                adapter.write_bytes(b"xyz")
                model.write_bytes(b"12345")
            for v in (*parents.values(), *refs.values()):
                v["bytes"] = 8
            self.assertEqual(len(d.checked()["refs"]), 12)
            model.write_bytes(b"1234")
            self.assertRaises(ValueError, d.checked)
            model.write_bytes(b"12345")
            refs["omit1"]["parameters"] += 1
            self.assertRaises(ValueError, d.checked)
            refs["omit1"]["parameters"] -= 1
            refs["omit1"]["adapter"] = d.LEFT
            self.assertRaises(ValueError, d.checked)

    def test_protocol(self):
        seen = [d.export_job()]
        for name in (*report.PRIMARY, *trial.EARLY):
            batch = list(trial.jobs(name))
            self.assertEqual(len(batch), 15)
            self.assertTrue(all(job.marker in batch[-1].requires for job in batch[:-1]))
            for job in batch:
                self.assertIn(d.READY, job.requires)
                self.assertEqual(job.command[-3:-1], (trial.SCRIPT.name, name))
            if name == trial.OTHER:
                self.assertIn(seen[-1].marker, batch[0].requires)
            seen += batch
        self.assertEqual(len(seen), len({v.key for v in seen}))
        self.assertEqual(len(seen), len({v.marker for v in seen}))
        self.assertEqual(len(set(report.pairs())), 17)
        for k in d.SITES:
            self.assertIn((d.LEFT, f"add{k}"), set(report.pairs()))
            self.assertIn((f"omit{k}", d.RIGHT), set(report.pairs()))

    def test_criterion(self):
        ok = (1, 0, 0, 0)
        self.assertTrue(report.consistent([ok] * 4))
        self.assertRaises(ValueError, report.consistent, [ok] * 3)
        for v in [(0, 0, 0, 0), (1, -1, 0, 0), (1, 0, -1, 0), (1, 0, 0, 1)]:
            self.assertFalse(report.consistent([ok] * 3 + [v]))

    def test_game_failures(self):
        import dense_scale_play_report as play

        games = {
            k: {
                "moves": "AB"[: k // 2],
                "done": k % 2 == 0 if k < 4 else True,
                "correct": k == 5,
            }
            for k in range(6)
        }
        self.assertEqual(play.breakdown(games, set(games)), [1] * 6)
        games[0]["correct"] = True
        self.assertRaises(ValueError, play.breakdown, games, {0})
        data = {
            "a-1": ({"done": False, "correct": False, "pred": ""}, (768, "limit")),
            "a-2": ({"done": True, "correct": True, "pred": "yes"}, (5, "early")),
        }
        self.assertEqual(play.decisions(data, {"a"}), [2, 1, 1, 0, 1, 0, 1])
        self.assertRaises(ValueError, play.decisions, data, {"b"})
