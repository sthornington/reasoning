"""Counterfactual signs, exact rollback, and independent tool orchestration."""

import asyncio
import contextlib
import io
import unittest

import dense_bias as bias
import dense_blind as blind
import dense_decision_files as files
import dense_decisions as data
import dense_verdict as v
import dense_verdict_report as report

d = files.d
t = files.t


class ComparisonTests(unittest.TestCase):
    def test_constant_offset_leaves_margin_order_intact(self):
        values = []
        targets = []
        for op, signal, _ in data.CELLS * 8:
            correct = op == signal
            targets.append([1, [], 0, data.YES if correct else data.NO, 12])
            values.append([data.YES, 0.5, 4 if correct else 2, 12, 0.1])
        self.assertEqual(bias.counts(values, targets, 0), (0, 32, 32, 64))
        shift = bias.fit(values, targets)
        self.assertEqual(shift, 3)
        self.assertEqual(bias.counts(values, targets, shift), (32, 64, 32, 32))
        values[0][0] = 0
        self.assertRaises(ValueError, bias.counts, values, targets, shift)

    def test_all_completion_calls_use_the_same_offset(self):
        class Client:
            def request(self, path, body, timeout):
                if path != "/completion":
                    return body
                ((token, shift),) = body["logit_bias"]
                return [
                    {
                        "generation_settings": {
                            "logit_bias": [{"token": token, "bias": shift}]
                        }
                    }
                ] * 2

        client = bias.Offset(Client(), 1.25)
        call = {"prompt": [[3], [2]]}
        self.assertEqual(client.request("/detokenize", call), call)
        client.request("/completion", call)
        self.assertEqual(client.verified, 2)
        self.assertNotIn("logit_bias", call)
        self.assertRaises(ValueError, client.request, "/completion", {"logit_bias": []})

    def test_paired_signs_count_only_non_ties(self):
        self.assertEqual(report.sign_test(3, 0), 0.25)
        self.assertEqual(report.sign_test(0, 0), 1)
        self.assertEqual(report.sign_test(1, 4), report.sign_test(4, 1))
        self.assertEqual(report.sign_test(2, 2), 1)

    def test_family_intervals_and_matched_files(self):
        self.assertEqual(report.paired_interval([0.25] * 8), (0.25, 0.25))
        self.assertRaises(ValueError, report.paired_interval, [1.0] * 64)
        lo, hi = report.paired_interval([1.0, -1.0] * 4)
        self.assertLess(lo, 0)
        self.assertGreater(hi, 0)
        impacts = [
            ([float(sum(i for i in range(26) if mask & (1 << i)))] * 8, [])
            for mask in v.m.MASKS
        ]
        ranked = v.selection(impacts)
        self.assertEqual(ranked["top"], list(range(8)))
        plans = files.s.plans(ranked, d.DECISIONS)
        high, low, draw, matched = (plans[k] for k in d.DECISIONS)
        self.assertTrue(set(high).isdisjoint(low))
        self.assertEqual(set(high), set(matched))
        self.assertEqual(len(draw), 16)
        self.assertEqual(set(high.values()), {0})
        self.assertEqual(set(matched.values()), {1})

    def test_matched_positions(self):
        fit, check = data.samples()
        self.assertEqual(len(fit), 64)
        self.assertEqual(len({r["user"] for r in fit + check}), 128)
        for split in (fit, check):
            for j in range(0, 64, 4):
                a, b, c, e = split[j : j + 4]

                def diff(x, y):
                    return {
                        i
                        for i, (p, q) in enumerate(
                            zip(x["user"], y["user"], strict=True)
                        )
                        if p != q
                    }

                self.assertEqual(len(diff(a, b)), 1)
                self.assertEqual(len(diff(a, c)), 1)
                self.assertFalse(diff(a, b) & diff(a, c))
                self.assertEqual(diff(a, b), diff(c, e))
                self.assertEqual(a["gold"], b["gold"])
                self.assertNotEqual(a["gold"].split()[0], c["gold"].split()[0])
                self.assertEqual(a["gold"].split()[1], e["gold"].split()[1])

    def test_rank_polarity_and_restoration(self):
        rows = []
        scores = []
        for op, signal, decoy in data.CELLS * 8:
            verdict = data.YES if op == signal else data.NO
            rows.append([1, [], 0, verdict, 12])
            gap = (2 * op - 1) * (signal * 4 - 2 + decoy)
            scores.append([verdict, decoy + signal, gap, 12, 0.01])
        stats = v.summarize(scores, rows)
        self.assertEqual(stats[0], [2] * 8)
        for item in stats[1]:
            self.assertEqual(item["relevant"], 4)
            self.assertEqual(item["other"], 1)
            self.assertEqual(item["pairs"], 4)
            self.assertEqual(item["correct"], 8)
        seq = [[mask, scores] for mask in v.m.MASKS]
        self.assertEqual(v.validate(seq, rows, v.m.MASKS)[27], stats)
        for i in (-1, -2):
            bad = seq.copy()
            bad[i] = [bad[i][0], scores[::-1]]
            self.assertRaises(ValueError, v.validate, bad, rows, v.m.MASKS)
        line = "0" + " 57445 0.1 2.5 12 0.3" * 64
        self.assertEqual(v.decode(line)[1][0][2], 2.5)
        for bad in (line[:-5], line.replace("2.5", "nan"), line.replace("2.5", "-2.5")):
            self.assertRaises(ValueError, v.decode, bad)

    def test_reader_and_registered_jobs(self):
        import campaign

        physical = v.source(True).split("int main(")[-1]
        self.assertNotIn(".write(", physical)
        self.assertIn("double(p[57445])-double(p[14089])", physical)
        self.assertIn(".write(", v.source())
        plan = list(campaign.plan())
        jobs = {j.key: j for j in plan}
        self.assertEqual(len(jobs), len(plan))
        for j in [
            *v.jobs(),
            *files.early(),
            *files.later(),
            *bias.jobs(),
            *blind.jobs(),
            *blind.jobs(long=True),
        ]:
            self.assertEqual(jobs[j.key], j)
        for mode in t.MODES:
            self.assertIn(files.REPLAY, files.job(files.ORDER[0], mode).requires)
        self.assertEqual(t.model(d.RETURN), t.model(d.PACKED))
        self.assertRaises(ValueError, blind.marker, d.ARMS[0], blind.LONG)
        self.assertNotEqual(blind.signature(3751), blind.signature(3752))

    def test_replay_complete_tool_trajectories(self):
        seed = 445
        commands = {}
        for book in blind.books(seed):
            for q in book.questions:
                history = []
                for kind in (*blind.e.NEEDS[q["need"]], None):
                    key = book.render(q, history, book.catalog, book)
                    if kind:
                        value = blind.e.keys(q)[kind]
                        target = ("FACT " if kind == "facts" else "WEB ") + value
                        history.append((kind, value))
                    else:
                        target = f"{blind.e.target(q, book.catalog)} {q['card']} {book.catalog[q['month']]['magnitude']}"
                    self.assertEqual(commands.setdefault(key, target), target)

        class Script:
            @staticmethod
            def generate(prompts, limit):
                return [(commands[p], 12, True) for p in prompts]

        with contextlib.redirect_stdout(io.StringIO()):
            rows = asyncio.run(blind.collect(Script(), blind.SHORT, seed))
        scores = blind.score(rows, blind.SHORT, seed)
        self.assertEqual(
            {k: len(val) for k, val in scores.items()},
            {"search": 64, "search pairs": 32, "reading": 64, "reading pairs": 32},
        )
        case = next(r for r in rows[0] if len(r["actions"]) == 3)
        last = case["actions"][-1]
        value = last[1].split()
        value[0] = "YES" if value[0] == "NO" else "NO"
        last[1] = " ".join(value)
        changed = blind.score(rows, blind.SHORT, seed)
        self.assertEqual(len(changed["search"]), 63)
        self.assertEqual(len(changed["search pairs"]), 31)
        self.assertEqual(len(changed["reading pairs"]), 32)
        self.assertRaises(ValueError, blind.score, rows[1:], blind.SHORT, seed)
