import re
import unittest

import dense_switch_fit as f
import dense_switch_replay as v

r, s, c = f.r, f.s, f.c


def solve(q):
    x = q.prompt
    if q.kind == "switch":
        a, state, presses, ask = re.search(
            r"Lamp (\w+) starts (\w+)\. .*repeats: (.*?)\. Is lamp \w+ now (\w+)\?", x
        ).groups()
        on = state == "on"
        for label in presses.split(", "):
            if label == a:
                on = not on
        return on == (ask == "on")
    if q.kind == "line":
        edges = dict(re.findall(r"(\w+) finished ahead of (\w+)\.", x))
        a, relation, b = re.search(r"Did (\w+) finish (\w+) (\w+)\?", x).groups()
        return (edges.get(edges.get(a)) == b) == (relation == "before")
    first, second, limit = map(int, re.findall(r"\b\d+\b", x))
    total = first + (second if q.kind == "total" else 0)
    return (total < limit) == ("less than" in x)


class TestSwitch(unittest.TestCase):
    def test_original_effect_excludes_check(self):
        import dense_switch_origin as effect

        base = [[0.0] * 10 for _ in range(4)]
        edited = [x.copy() for x in base]
        edited[0][4:6] = [2, -1]
        edited[1][4:6] = [4, -3]
        edited[2][4:6] = [50, 5]
        edited[3][9] = 87
        means, arms = effect.contrasts(base, edited, 2)
        self.assertEqual(means, (3, -2))
        self.assertEqual(arms["constant"][0][4:6], [3, -2])
        self.assertEqual(arms["remove both"][0][4:6], [47, 7])
        self.assertEqual(arms["remove gap"][0][4:6], [47.5, 7.5])
        self.assertEqual(arms["remove gap"][1][9], 87)
        self.assertEqual(arms["constant"][1][9], 0)
        self.assertEqual(arms["actual"], edited[2:])

    def test_exact_teacher_contrasts(self):
        doc = {"targets": {m: m for m in r.MODES}, "files": {m: m for m in r.MODES}}
        doc["targets"]["shared"] = "raw"
        with self.assertRaises(ValueError):
            f.duplicates(doc)
        doc["files"]["shared"] = "raw"
        self.assertEqual(f.duplicates(doc), [("raw", "shared")])

    def test_development_offset(self):
        import dense_switch_drift as drift

        panels = s.generate(17)
        qs, held = panels.values()
        split = drift.split(
            qs, held, [float(q.code == "ba") for q in qs] + [5.0] * len(held)
        )
        for values, q in zip(split, held, strict=True):
            self.assertEqual(values[1], float(q.code == "ba"))
            self.assertEqual(values[1] + values[2], values[3])

    def test_strict_groups(self):
        import dense_switch_report as report

        qs = s.generate(97)[s.TEST]
        replies = [[q.uid, q.answer, 2, True, "direct"] for q in qs]
        self.assertEqual(
            report.metrics(qs, replies)["all"][0],
            [384, 384, 192, 384, 64, 64, 64, 64, 64, 32],
        )
        index = next(i for i, q in enumerate(qs) if q.code == "ba")
        replies[index][3] = False
        self.assertEqual(
            report.metrics(qs, replies)["all"][0][3:], [383, 64, 64, 63, 63, 63, 31]
        )
        with self.assertRaises(ValueError):
            report.metrics(qs, replies[::-1])

    def test_counterbalance(self):
        import dense_switch_report as report

        qs = s.generate(778)[s.TEST]
        replies = [[q.uid, s.CODES[q.code][0], 2, True, "direct"] for q in qs]
        self.assertEqual(
            report.metrics(qs, replies)["all"][0],
            [384, 384, 384, 192, 0, 0, 0, 0, 0, 0],
        )

    def test_invalid_deadline(self):
        qs = s.generate(88)[s.TEST]
        rows = [[q.uid, q.answer, 2, True, "direct"] for q in qs]
        v.old.validate(qs, rows, 24)
        rows[0][2] = 25
        with self.assertRaises(ValueError):
            v.old.validate(qs, rows, 24)
        with self.assertRaises(ValueError):
            v.old.validate(qs, rows, 768)

    def test_parse(self):
        for seed in (610, 755):
            train, held = s.generate(seed).values()
            self.assertEqual((len(train), len(held)), (288, 384))
            for q in (*train, *held):
                self.assertEqual(s.CODES[q.code][int(not solve(q))], q.answer)
            self.assertFalse({q.group for q in train} & {q.group for q in held})
            self.assertNotIn("switch", {q.kind for q in train})

    def test_validation(self):
        panels = s.generate(812)
        panels[s.TEST][0] = panels[s.TEST][1]
        with self.assertRaises(ValueError):
            s.validate(panels)

    def test_projection_uses_no_answers(self):
        qs = s.generate(73)[s.TRAIN]
        yes = [f.response(q, q.answer) for q in qs]
        raw = [-v for v in yes]
        result = f.signals(qs, raw, yes)
        self.assertEqual(result["shared"], raw)
        self.assertEqual(result["local"], yes)
        self.assertEqual(
            sum(v != x for v, x in zip(result["flipped"], raw, strict=True)), 144
        )
        scrambled = [q._replace(answer="hidden", side=1 - q.side) for q in qs]
        self.assertEqual(result, f.signals(scrambled, raw, yes))
        self.assertEqual(f.projected(qs, [1] * len(qs)), [0] * len(qs))
        with self.assertRaises(ValueError):
            f.projected(s.generate(73)[s.TEST], [0] * 384)

    def test_logits(self):
        import numpy as np

        qs = s.generate(73)[s.TRAIN]
        values = np.random.default_rng(14).normal(size=(len(qs), 4))
        votes = np.linspace(-1, 1, len(qs))
        b = f.target(qs, values, votes)
        self.assertEqual(b.shape, (352, 4))
        self.assertFalse(b[288:].any())
        for i, q in enumerate(qs):
            y, n = [f.VOCAB.index(k) for k in s.CODES[q.code]]
            scores = values[i] + b[i]
            self.assertAlmostEqual(scores[y] - scores[n], votes[i] * 3)
            self.assertAlmostEqual(
                max(scores[y], scores[n]), max(values[i, y], values[i, n])
            )
            self.assertTrue(all(v == 0 for k, v in enumerate(b[i]) if k not in (y, n)))

    def test_explicit_label(self):
        qs = s.generate(73)[s.TEST]
        for q in qs:
            self.assertEqual(f.response(q, ""), 0)
            self.assertEqual(f.response(q, q.answer + " extra"), 0)
            self.assertNotEqual(f.response(q, " " + q.answer.lower() + " "), 0)

    def test_splits(self):
        jobs = [
            s.job(),
            f.teacher.job(),
            f.job(),
            *r.jobs(),
            *v.old.jobs(v.SHORT),
            *v.old.jobs(v.LONG),
        ]
        for mode in v.MODES:
            jobs.extend(v.jobs(mode))
        by = {a.marker: a for a in jobs}
        self.assertEqual(len(by), len(jobs))
        self.assertIn(f.teacher.marker(s.TRAIN), by[r.READY].requires)
        self.assertNotIn(f.teacher.marker(s.TEST), by[r.READY].requires)
        self.assertNotEqual(f.teacher.marker(s.TRAIN), f.teacher.marker(s.TEST))
        self.assertNotIn(r.READY, by[r.marker(c.BASE)].requires)
        for m in f.r.MODES:
            for mode in v.MODES:
                self.assertIn(v.marker(m, mode), by[v.marker(c.RESET, mode)].requires)
                self.assertIn(r.marker(c.RESET), by[v.marker(m, mode)].requires)
        self.assertEqual(v.stage().inputs, v.old.inputs)
        self.assertNotEqual(v.stage().ROOT, v.old.ROOT)
        self.assertEqual(f.TOKENS, (57445, 14089, 1349, 1398))


class TestPremiseExchange(unittest.TestCase):
    def test_alignment(self):
        import dense_switch_exchange as x

        qs = s.generate(771)[s.TEST]
        pairs = x.partners(qs)
        ids = [[5, i + 10, 2] for i in range(len(qs))]
        v = x.arrange(ids, pairs, x.REPEATS)
        self.assertEqual(len(v), 784)
        for i, j in enumerate(pairs):
            self.assertEqual((v[2 * i], v[2 * i + 1]), (ids[j], ids[i]))
            self.assertEqual(i, pairs[j])
            self.assertNotEqual(qs[i].answer, qs[j].answer)
        ids[0].append(2)
        with self.assertRaises(ValueError):
            x.arrange(ids, pairs, ())
        with self.assertRaises(ValueError):
            x.partners(qs[1:])

    def test_decoder(self):
        import dense_switch_exchange as x

        words = [
            bytes(4) + x.base.trace.REC.pack(0, 0, 0, 0, a, 1 - a, 0, 0, 1349, 0)
            for a in (0, 1)
        ]

        def sample(i):
            return b"".join(
                words[1 - i if k == "target" or k.endswith("-full") else i]
                for k in x.base.ORDER
            )

        first, second = sample(0), sample(1)
        self.assertEqual(len(x.decode(first + second + first, 1, [1, 0], [0])), 2)
        for raw in (
            first + first + first,
            first + second + second,
            first[:-1] + second + first,
            first[: -len(words[0])] + words[1] + second + first,
        ):
            with self.assertRaises(ValueError):
                x.decode(raw, 1, [1, 0], [0])

    def test_distances(self):
        import dense_switch_exchange_report as y

        qs = s.generate(889)[s.TEST]

        def token(q):
            a = [0.0] * 10
            k = ("A", "B", "C", "D", "YES", "NO").index(q.answer)
            a[k] = 1
            a[-2:] = [y.TOKENS[q.answer], 1] if k < 2 else [1349, 0]
            self.assertEqual(y.margin(q, a), f.response(q, q.answer))
            return a

        scores = []
        for i, j in enumerate(y.x.partners(qs)):
            v = {"target": token(qs[j]), "other": token(qs[i])}
            for layer in y.x.base.LAYERS:
                for part in ("prefix", "suffix"):
                    use = (layer <= 8) == (part == "prefix")
                    v[f"{layer}-{part}"] = v["target" if use else "other"]
            scores.append(v)
        data = y.compare(qs, scores)
        self.assertEqual(len(y.crossing(data)), 12)
        for parts in data.values():
            self.assertEqual(parts[8, "prefix"], (0, 0, 32, 32, 0, 32))
            self.assertEqual(parts[14, "prefix"], (1, 0, 0, 0, 0, 32))
            parts[14, "suffix"] = parts[14, "prefix"]
        self.assertFalse(y.crossing(data))


class TestDecisionProduct(unittest.TestCase):
    def test_labels_and_pairs(self):
        import numpy as np

        import dense_switch_product as p

        qs = s.generate(771)[s.TRAIN]
        rows = [[q.uid, q.answer, 2, True, "direct"] for q in qs]
        y = p.labels(qs, rows)
        self.assertTrue(np.array_equal(y[:, 0], y[:, 1] * y[:, 2]))
        self.assertTrue(np.array_equal(y[:, 0], y[:, 3] * y[:, 4]))
        self.assertEqual(np.sum(y[:, 1] != y[:, 3]), 144)
        self.assertTrue(
            np.array_equal(
                y,
                p.labels(
                    [q._replace(answer="hidden", side=1 - q.side) for q in qs], rows
                ),
            )
        )
        for count in p.rank(qs, y, y).values():
            self.assertEqual(count, [24, 48, 288])
        z = y.copy()
        z[:, 1] = 0
        self.assertEqual(p.rank(qs, y, z)["product"], [0, 0, 0])
        with self.assertRaises(ValueError):
            p.labels(qs, rows[::-1])

    def test_group_exclusion(self):
        import numpy as np

        import dense_switch_product as p

        folds = np.repeat(np.arange(8), 12)
        x = np.eye(8)[folds]
        y = np.ones((len(x), 5))
        self.assertFalse(np.any(p.cross(x, y, folds)))
        x = np.ones((len(x), 2))
        self.assertTrue(np.allclose(p.cross(x, y, folds), 84 / (84 + p.RIDGE)))
        cv = [{m: [0, 0, 0] for m in p.METHODS} for _ in p.LAYERS]
        cv[7]["direct"] = [0, 1, 10]
        cv[3]["direct"] = [0, 0, 20]
        cv[22]["product"] = [1, 2, 12]
        self.assertEqual(p.select(cv), {"direct": 7, "product": 22, "reversed": 0})


class TestSignedChannels(unittest.TestCase):
    def test_delta(self):
        import numpy as np

        import dense_switch_pair as a

        rng = np.random.default_rng(816)
        gate, up, down = (rng.normal(size=(16, 8)) for _ in range(3))
        down = down.T
        pair = [1, 11]
        g, u, value = rng.normal(size=(3, 8))
        left = rng.normal(size=(4, 16)).astype("<f2")
        right = rng.normal(size=(8, 4)).astype("<f2")
        old = {a.DOWN + a.A: left, a.DOWN + a.B: right}
        applied = down + 0.5 * right.astype(float) @ left.astype(float)
        for sign in a.MODES.values():
            new = a.restrict(
                old, pair, gate[pair], up[pair], applied[:, pair], g, u, value, sign
            )
            for name, weight, expect in (
                (a.GATE, gate, [g, -g]),
                (a.UP, up, [u, u]),
                (a.DOWN, down, np.column_stack((value, -value)) * (sign or 0)),
            ):
                base = applied if name == a.DOWN else weight
                target = base.copy()
                if sign is not None:
                    if name == a.DOWN:
                        target[:, pair] = expect
                    else:
                        target[pair] = expect
                b = new[name + a.B].astype(float)
                w = weight + 2 / b.shape[1] * b @ new[name + a.A].astype(float)
                np.testing.assert_allclose(w, target, atol=0.003)
                if sign is None:
                    np.testing.assert_array_equal(w, target)

    def test_writer(self):
        import numpy as np

        import dense_switch_pair as a

        rng = np.random.default_rng(71)
        heads = rng.normal(size=(4, 16))
        gain = rng.normal(size=16)
        v = a.design(heads, gain, 3, 0.7)
        np.testing.assert_allclose((heads * gain) @ v * 0.7 / 3, [1.5, -1.5, 1.5, -1.5])

    def test_isolation(self):
        import dense_switch_pair_trial as pair

        b = pair.replay()
        self.assertNotEqual(b.ROOT, v.ROOT)
        self.assertNotEqual(b.stage().t.deployment, v.stage().t.deployment)
        for mode in v.MODES:
            jobs = list(pair.jobs(mode))
            self.assertTrue(all(pair.a.READY in j.requires for j in jobs))
            for j in jobs[:-1]:
                self.assertIn(j.marker, jobs[-1].requires)
            self.assertEqual(v.marker(c.BASE, mode), b.marker(c.BASE, mode))
