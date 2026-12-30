import re
import unittest

import dense_preference as p


class PreferenceChecks(unittest.TestCase):
    def test_work(self):
        import dense_whole_report as w

        a = [1, 1, 0, 0, 1, 0, 0, 1, -1, 0, 0, -1]
        b = [-1, 0, 0, -1, 0, 0, 0, -1, 0, 0, 0, 0]
        self.assertEqual(w.work_changes([a, b]), (1, 1, 1, -1))
        for bad in ([], [a], [a[:-1], b], [a, b[:-4]], [[2] * 4, [0] * 4]):
            with self.assertRaises(ValueError):
                w.work_changes(bad)

    def test_panels(self):
        excluded = p.c.panels(347)
        prompts = [q for batch in excluded.values() for q in batch]
        rows = p.panels(prompts)
        self.assertEqual(rows, p.panels(prompts))
        seen = {v.prompt.split(". ", 1)[1] for v in prompts}
        for split, batch in rows.items():
            self.assertEqual(len(batch), 128)
            for i in range(0, len(batch), 4):
                a, b, d, e = batch[i : i + 4]
                self.assertEqual([b.yes, d.yes, e.yes], [not a.yes, not a.yes, a.yes])
            for v in batch:
                body = v.prompt.split(". ", 1)[1]
                self.assertNotIn(body, seen)
                seen.add(body)
                if split not in (p.A, p.B):
                    continue
                names = re.findall(r"\b(?:" + "|".join(p.c.NAMES) + r")\b", body)
                numbers = list(map(int, re.findall(r"\d+", body)))
                if v.domain == "balance":
                    x, y, z = numbers
                    self.assertEqual(v.yes, (x - y > z) == ("more" in body))
                elif v.domain == "logic":
                    s, t, u, w, x, y = names
                    self.assertEqual(v.yes, (x, y) in [(s, t), (u, w)])
                elif v.domain == "lookup":
                    x, y = names
                    self.assertEqual(v.yes, x != y)
                else:
                    a, b, y = names
                    if split == p.A:
                        limit, x1, x2 = numbers
                    else:
                        x1, x2, limit = numbers
                    self.assertEqual(v.yes, {a: x1, b: x2}[y] >= limit)
        self.assertEqual(len(seen), 448 + 512)

    def test_self_supervision(self):
        import numpy as np

        rng = np.random.default_rng(392)
        x = rng.normal(size=(48, 104))
        g = rng.normal(size=(17, 104))
        y = np.arange(-24, 24, dtype="d") / 16
        a, info = p.solve(x, g, y, False)
        b, _ = p.solve(x, g, y.reshape(-1, 4)[:, ::-1].ravel(), False)
        np.testing.assert_array_equal(a, b)
        u, moved = p.solve(x, g, y, True)
        self.assertLess(info["error"], moved["error"])
        self.assertLess(info["guard"], 0.005)
        self.assertFalse(np.allclose(a, u))
        predicted = (x @ a.astype("d")).reshape(-1, 4).mean(axis=1)
        np.testing.assert_allclose(predicted, -y.reshape(-1, 4).mean(axis=1), atol=0.1)
        with self.assertRaises(ValueError):
            p.solve(x[1:], g, y[1:], False)
