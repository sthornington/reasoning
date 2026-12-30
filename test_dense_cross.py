import random
import re
import unittest

import dense_cross_direct as direct

t = direct.trial
f = t.fit
m = f.study
n = m.net
c = n.cases


class CrossedDesign(unittest.TestCase):
    def test_groups_and_partitions(self):
        data = c.panels(3629)
        prompts = set()
        for name, items in data.items():
            self.assertEqual(len(items), 16 * c.COUNTS[name])
            for i in range(0, len(items), 4):
                group = items[i : i + 4]
                self.assertEqual(len({item.domain for item in group}), 1)
                self.assertEqual(
                    len({item.prompt.split(". ", 1)[0] for item in group}), 1
                )
                a, b, d, e = [x.yes for x in group]
                self.assertEqual([b, d, e], [not a, not a, a])
                for item in group:
                    body = item.prompt.split(". ", 1)[1]
                    self.assertNotIn(body, prompts)
                    prompts.add(body)
            for domain in c.DOMAINS:
                self.assertEqual(
                    sum(x.domain == domain for x in items), 4 * c.COUNTS[name]
                )
        self.assertEqual(len(prompts), 448)

    def test_balances(self):
        rng = random.Random(37)
        for split in c.SPLITS:
            for item in c.group("balance", split, rng, 8214):
                _, start, spent, target = map(int, re.findall("[0-9]+", item.prompt))
                self.assertEqual(
                    item.yes, (start - spent > target) == ("more" in item.prompt)
                )
                self.assertNotEqual(start - spent, target)
        with self.assertRaises(ValueError):
            c.group("unknown", c.CHECK, rng, 1001)

    def test_quartet(self):
        rows = [[5, 1], [9, 2], [11, 3], [15, 4]]
        cross, shared = m.components(rows)
        self.assertEqual(list(cross), [0.0, 0.0])
        self.assertEqual(list(shared), [10.0, 2.5])
        for s, row in zip([1, -1, -1, 1], rows, strict=True):
            row[0] += 3 * s
        changed, common = m.components(rows)
        self.assertEqual(list(changed), [3.0, 0.0])
        self.assertEqual(shared, common)
        reverse, _ = m.components(rows[2:] + rows[:2])
        self.assertEqual(list(reverse), [-3.0, 0.0])

    def test_map(self):
        items = c.group("logic", c.FIT, random.Random(12), 3299)
        rows = [
            [[8, 0, 2, 0], [8, 0, 2 + (1 if x.yes else -1), 0], [8, 0, 4, 0]]
            for x in items
        ]
        self.assertEqual(m.movement(rows, items), [1.0, 0.0])
        self.assertEqual(m.selection([0.0] * 26), [0, 1])
        self.assertEqual(m.selection([0.02, -0.01, 0.8, 0.8] + [-1.0] * 22), [2, 1])
        with self.assertRaises(ValueError):
            m.selection([2.3] * 25)

    def test_native(self):
        a = b"0 -1 34 11 5.5 -3\n0 0 34 22 2 -1\n"
        self.assertEqual(n.decode(a, 1, 1)[0][1], [34, 22, 2.0, -1.0])
        for bad in (a + a, a.replace(b"0 0 34", b"0 0 24"), a.replace(b"5.5", b"nan")):
            with self.assertRaises(ValueError):
                n.decode(bad, 1, 1)
        q = c.Item("logic", "generic", True)
        self.assertEqual(
            n.payload([q], []), n.payload([c.Item("logic", q.prompt, False)], [])
        )
        self.assertTrue(n.payload([[1, 2]], []).endswith(b"-2\n1 2\n"))

    def test_weight_controls(self):
        import numpy as np

        rng = np.random.default_rng(314)
        x = rng.normal(size=(48, 96))
        g = rng.normal(size=(13, 96))
        y = rng.normal(size=(12, 16))
        y = (y[:, None, :] * np.array([1, -1, -1, 1])[None, :, None]).reshape(-1, 16)
        records, fraction = f.solve(x, y, g)
        self.assertTrue(0 < fraction <= 1)
        a, b, base = records[f.TRANSFER]
        aa, bb, reverse = records[f.INVERSE]
        self.assertEqual(a.shape, (8, 96))
        self.assertEqual(b.shape, (16, 8))
        np.testing.assert_array_equal(a, -aa)
        np.testing.assert_array_equal(b, bb)
        self.assertLess(base["error"], reverse["error"])
        self.assertLess(base["guard"], 0.02)
        perm = f.rearrange(y)
        self.assertFalse(np.allclose(perm, y))
        np.testing.assert_allclose(y.T @ y, perm.T @ perm)
        with self.assertRaises(ValueError):
            f.solve(x, y * 0, g)

    def test_free(self):
        cfg = {"batch": 24, "budget": 768, "role": "teacher"}
        data = {"rows": [[i, "YES", 15, True, "native", 0.2] for i in range(24)]}
        doc = {"config": cfg, "data": data, "digest": direct.digest(data)}
        self.assertEqual(direct.verify(doc, cfg, True), data)
        with self.assertRaises(ValueError):
            direct.verify(doc, cfg)
        data["rows"][3][3] = False
        doc["digest"] = direct.digest(data)
        with self.assertRaises(ValueError):
            direct.verify(doc, cfg, True)


class CrossReportChecks(unittest.TestCase):
    def test_margin_and_complete(self):
        import dense_cross_report as r

        items = c.group("evidence", c.FIT, random.Random(11), 8412)
        signs = [1 if q.yes else -1 for q in items]
        idx = list(range(4))
        old = [v + 3 for v in signs]
        avg, correct, full, ordered = r.stats(items, old, idx)
        self.assertEqual((avg, len(correct), full, ordered), (1, 2, set(), 1))
        self.assertEqual(
            r.comparison(items, idx, signs, old)[2:], [4, 2, 0, 1, 1, 1, 0]
        )
        self.assertEqual(r.stats(items, [0.0] * 4, idx)[-1], 0)
        with self.assertRaises(ValueError):
            list(r.panels(items[:3]))

    def test_offset(self):
        import dense_cross_report as r

        values = [2, 4, 4, 2, -2, -6, -6, -2]
        self.assertEqual(r.recenter(values), (3.5, [-1, 1, 1, -1, 2, -2, -2, 2]))
        for invalid in ([], values[:-1]):
            with self.assertRaises(ValueError):
                r.recenter(invalid)

    def test_order(self):
        import dense_cross_order as o

        rows = o.items()
        self.assertEqual(len({v.prompt for v in rows}), 512)
        ids = [v.prompt.split(". ")[0] for v in rows[:64]]
        self.assertEqual(len(set(ids)), 16)
        for j, cell in enumerate(o.CELLS):
            batch = rows[64 * j : 64 * (j + 1)]
            self.assertEqual(ids, [v.prompt.split(". ")[0] for v in batch])
            for v in batch:
                keys = re.findall(r"\b(?:" + "|".join(o.NAMES) + r")\b", v.prompt)
                self.assertEqual(len(keys), 2)
                self.assertEqual(v.yes, keys[0] != keys[1])
                self.assertEqual("report" in v.prompt, bool(cell[0]))
                self.assertEqual("search" in v.prompt, bool(cell[2]))
                self.assertEqual(
                    v.prompt.split(". ")[1].startswith(("The only", "You have")),
                    bool(cell[1]),
                )
        for a in range(3):
            hits = [bool(cell[a]) for cell in o.CELLS for _ in range(64)]
            self.assertEqual(o.effects(hits, a), [256, 0, 16, 0, 0])
            self.assertEqual(o.effects(hits, (a + 1) % 3), [0, 0, 0, 0, 16])
            self.assertEqual(o.effects([not v for v in hits], a), [0, 256, 0, 16, 0])
        with self.assertRaises(ValueError):
            o.effects([True], 0)

    def test_preserve_product(self):
        import numpy as np

        import dense_cross_tools as tools

        a, b = "blk.9.ffn_down.weight.lora_a", "blk.9.ffn_down.weight.lora_b"

        def pair(rank):
            return {
                a: np.ones((rank, n.WIDTHS[9]), dtype="<f2"),
                b: np.ones((n.DIM, rank), dtype="<f2"),
            }

        old, edit = pair(4), pair(8)
        for extra, target in (({}, 8), (edit, 16)):
            out = tools.join(old, extra, set(old))
            actual = out[b][:3].astype("d") @ out[a][:, :3] * (8 / tools.RANK)
            np.testing.assert_allclose(actual, target)
        with self.assertRaises(ValueError):
            tools.join(old, {a: edit[a]}, set(old))


class Retry(unittest.TestCase):
    def test_keep_wrong_and_late(self):
        import dense_retry_report as r

        ref = [[i, "A", 20, True] for i in range(8)]
        qs = [(i, "prompt", "A") for i in range(8)]
        ref[3][1] = "B"
        ref[0][1:4] = ["", 768, False]
        extra = [[0, "A", 1844, True]]
        self.assertEqual(
            r.combined(ref, extra, qs), [(4, 4, {0}, {0}), (3, 4, set(), {0})]
        )
        for bad in ([], extra * 2, extra + [[3, "A", 21, True]]):
            with self.assertRaises(ValueError):
                r.combined(ref, bad, qs)
