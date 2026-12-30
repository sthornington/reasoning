"""Projection, controls, native packing and stage-specific scoring."""

import unittest
from itertools import pairwise

import numpy as np

import dense_stage as s
import dense_stage_fit as f
import dense_stage_report as r


class StageTests(unittest.TestCase):
    def test_lower_yes_preserves_request_competition(self):
        class Recorder:
            def request(self, path, body, timeout):
                ((token, level),) = body["logit_bias"]
                self.token = token
                self.level = level
                return {
                    "generation_settings": {
                        "logit_bias": [{"token": token, "bias": level}]
                    }
                }

        client = Recorder()
        offset = s.bias.Offset(client, -2, s.data.YES)
        offset.request("/completion", {"prompt": [[0]]})
        self.assertEqual((client.token, client.level), (s.data.YES, -2))
        original = [3, 2, 19267, 3.5]
        self.assertEqual(r.prediction(original), 19267)
        self.assertEqual(r.prediction(original, 2), s.data.NO)
        self.assertEqual(r.prediction([1, 2, 19267, 3.5]), 19267)

    def test_history_order_and_hidden_observation(self):
        a, b = s.pending()
        self.assertEqual(len(a), 48)
        self.assertEqual(len(b), 48)
        self.assertTrue({x["user"] for x in a}.isdisjoint(x["user"] for x in b))
        for panel in (a, b):
            self.assertEqual(len({x["user"] for x in panel}), 48)
            self.assertEqual(sum(x["gold"].startswith("FACT ") for x in panel), 16)
            self.assertEqual(sum(x["gold"].startswith("WEB ") for x in panel), 32)
        for fam in range(16):
            h = [s.data.example(fam, 0, value, 1, pending=True) for value in (0, 1)]
            self.assertEqual(*h)
            x, y = [s.data.example(fam, 0, value, 1) for value in (0, 1)]
            self.assertNotEqual(x["gold"].split()[0], y["gold"].split()[0])

    def test_fit_has_separate_stage_targets_and_true_controls(self):
        x = np.zeros((s.COUNT, s.DIM))
        old = np.zeros(s.DIM, dtype="i2")
        # One exactly writable direction per stage and one unavailable coordinate.
        for j, sl in enumerate(s.GROUPS.values()):
            x[sl, 16 * j] = 32
        x[:, 1] = 32
        old[1] = -4
        step = np.full(s.DIM, 1 / 16)
        controls = f.plans(x, old, step, 2)
        direct = controls[s.GUIDED]
        self.assertEqual(np.flatnonzero(direct).tolist(), [0])
        np.testing.assert_equal(controls[s.REVERSE], -direct)
        np.testing.assert_equal(x @ (direct * step), [2] * 64 + [0] * 112)
        np.testing.assert_equal(x @ (controls[s.FLAT] * step), [2] * s.COUNT)
        np.testing.assert_equal(x @ (controls[s.MATCHED] * step), [0] * s.COUNT)
        self.assertEqual(controls[s.MATCHED].sum(), 1)
        self.assertEqual(controls[s.MATCHED][:16].sum(), 1)
        self.assertRaises(ValueError, f.plans, x, old, step, 0)
        self.assertRaises(ValueError, f.plans, x[:-1], old, step, 2)
        self.assertRaises(ValueError, f.plans, x, np.full(s.DIM, 3), step, 2)

    def test_real_format_code_round_trip(self):
        import bit_tensors

        gg = bit_tensors.library()
        raw = np.random.default_rng(1807).integers(0, 256, (12, 110), dtype="u1")
        raw[:, 108:] = np.array([0, 24], dtype="u1")
        codes, scale = f.codes.layout(raw, f.INDEX)
        x = np.random.default_rng(1808).normal(size=(s.COUNT, s.DIM))
        arms = f.plans(x, codes.ravel(), scale.ravel(), 3.0)
        for delta in arms.values():
            self.assertLessEqual(np.count_nonzero(delta), f.LIMIT)
            changed = codes + delta.reshape(codes.shape)
            updated = f.codes.replace(raw, f.INDEX, changed)
            np.testing.assert_equal(f.codes.replace(updated, f.INDEX, codes), raw)
            np.testing.assert_equal(
                gg.dequantize(updated, gg.GGMLQuantizationType.Q3_K), changed * scale
            )
        a, b = arms[s.GUIDED], arms[s.MATCHED]
        self.assertFalse(np.any(a * b))
        self.assertEqual(
            sorted((i // 16, a[i]) for i in np.flatnonzero(a)),
            sorted((i // 16, b[i]) for i in np.flatnonzero(b)),
        )

    def test_guard_counts_and_repeats(self):
        state = [3.0, 3.0, 1.0, 19267.0, 0.0]
        changed = [3.0, 3.0, 4.0, 19267.0, 0.0]
        request = [3.0, 3.0, 1.0, 19267.0, 6.0]
        rows = [[[], s.data.NO]] * 64 + [[[], 19267]] * 112
        outcome = r.stats(
            [state] * 64 + [request] * 112,
            [changed] * 64 + [request] * 112,
            [[0, 1, 1]],
            rows,
        )
        self.assertEqual(outcome["verdict"][:5], (64, 64, 64, 0, 64))
        self.assertEqual(outcome["lookup"][:5], (48, 48, 0, 0, 48))
        self.assertEqual(outcome["pairs"], 32)
        self.assertEqual(r.indirect([state], [changed], [[0, 1, 1]]), [0, 0, 0, 0])
        moved = [6.0, 4.0, 4.0, 14.0, 0.0]
        self.assertEqual(r.indirect([state], [moved], [[0, 1, 0.5]]), [1, 1, 1.5, 1])
        n = s.gpu.f.CAPTURE.size
        raw = bytes(n * (2 * s.COUNT + len(s.REPEATS)))
        s.verify_repeats(raw)
        self.assertRaises(ValueError, s.verify_repeats, raw[:-1] + b"X")
        self.assertRaises(ValueError, s.verify_repeats, raw[:-1])

    def test_distraction_and_action_scoring(self):
        book = r.b.books(128)[0]
        q = next(q for q in book.questions if q["need"] == "both")
        i = q["family"] + r.b.N
        distract = book.CARDS[i].split()[-1][:-1]
        a = book.catalog[book.MONTHS[book.TOPICS[i]]]["magnitude"]
        wrong = ["answer", f"NO {distract} {a}", 5]
        self.assertEqual(r.trajectory(book, q, [wrong]), "decoy")
        fact = ["facts", q["name"], 4]
        web = ["web", q["month"], 7]
        self.assertEqual(r.trajectory(book, q, [fact, wrong]), "later")
        self.assertEqual(r.trajectory(book, q, [fact, web, wrong]), "citation")
        y = r.b.e.target(q, book.catalog)
        n = "NO" if y == "YES" else "YES"
        for v, label in ((y, "right"), (n, "verdict")):
            ans = [
                "answer",
                f"{v} {q['card']} {book.catalog[q['month']]['magnitude']}",
                9,
            ]
            self.assertEqual(r.trajectory(book, q, [fact, web, ans]), label)

    def test_campaign_registration_and_control_order(self):
        import campaign

        plan = list(campaign.plan())
        by_key = {j.key: j for j in plan}
        self.assertEqual(len(by_key), len(plan))
        for j in [*s.initial(), *s.follow(), *s.later(), *s.bias.compare()]:
            self.assertEqual(by_key[j.key], j)
        for a, b in pairwise(s.ORDER):
            self.assertIn(s.marker(a), by_key["stage-capture-" + b].requires)
        for k in s.ARMS:
            self.assertIn(s.marker(s.RESET), by_key["stage-tools-" + k].requires)
            self.assertIn(
                s.t.marker(s.RESET, "tools"), by_key["stage-blind-" + k].requires
            )
        self.assertEqual(s.t.model(s.RESET), s.t.model(s.d.PACKED))
        self.assertRaises(ValueError, r.b.marker, s.GUIDED, r.b.LONG)
