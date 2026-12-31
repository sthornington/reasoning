import unittest
from copy import deepcopy
from io import StringIO
from types import SimpleNamespace

import cognition
import dense_opening_play_report as r

p, g = r.p, r.g


class Autonomous(unittest.TestCase):
    def setUp(self):
        self.games = g.draw(13, {"ABZ"})
        self.inputs = (
            [],
            self.games,
            {req: [22, 34] for req in g.live.pr.prompts([], self.games)},
        )
        self.buffers = {"model": 1000, "adapter": 2, "KV": 1000, "compute": 20}

    def run_fake(self, mode):
        entries = []
        for turn in range(3):
            for k, w, t in self.games:
                s = k[turn] if turn < 2 else "".join(k[w.index(a)] for a in t)
                count = int(mode in p.VOTES and turn == 2)
                entries.append(f"FINAL closed 13 1 {count} {s.encode().hex()}\n")
        proc = SimpleNamespace(stdin=StringIO(), stdout=StringIO("".join(entries)))
        arm = p.session(proc, mode, (11,) * 10 if mode in p.VOTES else (), self.inputs)
        return arm, proc.stdin.getvalue().splitlines()

    def arms(self):
        return {mode: self.run_fake(mode)[0] for mode in g.ARMS}

    def test_draw_preserves_pair_and_balance(self):
        self.assertEqual(self.games, g.draw(13, {"ABZ"}))
        self.assertEqual(len(set(self.games)), 48)
        keys = {k for k, _, _ in self.games}
        self.assertNotIn("ABZ", keys)
        self.assertEqual(len(keys), 4)
        for k in keys:
            for side in range(2):
                group = [(w, t) for n, w, t in self.games[side::2] if n == k]
                self.assertEqual(len(group), 6)
                for v in zip(*group):
                    self.assertEqual(set(v), set(g.PERMS))
        for a, b in zip(self.games[::2], self.games[1::2]):
            self.assertEqual(a[:2], b[:2])
            self.assertEqual(sum(x != y for x, y in zip(a[2], b[2])), 2)

    def test_only_final(self):
        result, lines = self.run_fake(p.FIXED)
        self.assertEqual(lines[::13][:8], ["2 12 0"] * 8)
        self.assertTrue(all(z.startswith("2 12 10 ") for z in lines[::13][8:]))
        self.assertEqual(sum(result["changes"]), 48)
        self.assertEqual(sum(t["correct"] for t in result["games"]), 48)
        with self.assertRaises(ValueError):
            p.final(
                [cognition.game_prompt("ABC", s, "312") for s in ("", "one\ntwo\n")]
            )

    def test_packed_policy(self):
        self.assertEqual(len(p.pack([13] * 10)), 40)
        for x in (2, 35, -1, 131072, True):
            with self.assertRaises(ValueError):
                p.pack([x] + [13] * 9)
        with self.assertRaises(ValueError):
            p.pack([8] * 11)

    def test_rollback_and_simulator(self):
        arms = self.arms()
        p.validate(self.inputs, arms, self.buffers)
        for mode, field, bad in (
            (p.FREE, "history", "bad"),
            (p.FIXED, "moves", ""),
            (p.MODAL, "correct", False),
            (p.RESET, "final", ""),
        ):
            z = deepcopy(arms)
            z[mode]["games"][0][field] = bad
            with self.assertRaises(ValueError):
                p.validate(self.inputs, z, self.buffers)
        arms[p.RESET]["calls"][-1][1][-1][0] += 1
        with self.assertRaises(ValueError):
            p.validate(self.inputs, arms, self.buffers)

    def test_no_override_during_observations(self):
        arms = self.arms()
        arms[p.MODAL]["changes"][70] = 1
        with self.assertRaises(ValueError):
            p.validate(self.inputs, arms, self.buffers)

    def test_primary_requires_exact(self):
        z = self.arms()[p.FIXED]["games"]
        t = r.score(self.games, z)
        z[0]["final"] = " ".join(z[0]["final"])
        z[0]["correct"] = False
        b = r.score(self.games, z)
        self.assertEqual([len(x) for x in b], [47, 23, 48, 24, 48])
        self.assertFalse(r.passes(t, b, b, b))
        self.assertTrue(r.passes(t, b, t, b))
        self.assertFalse(r.passes(t, b, t, t))
        self.assertFalse(r.passes(b, b, t, b))
        z[2]["correct"] = False
        z[2]["final"] = "bad"
        z[0]["correct"] = True
        z[0]["final"] = z[0]["final"].replace(" ", "")
        self.assertFalse(r.passes(t, b, r.score(self.games, z), b))

    def test_incomplete_play(self):
        z = self.arms()[p.FREE]["games"]
        z[0].update(correct=False, history="", moves="", done=False)
        del z[0]["final"]
        self.assertEqual([len(x) for x in r.score(self.games, z)], [47, 23, 47, 23, 47])
        with self.assertRaises(ValueError):
            r.score(self.games[:-1], z[:-1])

    def test_order(self):
        jobs = (*g.jobs(), *p.jobs())
        seen = set()
        for j in jobs:
            self.assertNotIn(j.marker, seen)
            self.assertTrue(set(j.requires) & {x.marker for x in jobs} <= seen)
            seen.add(j.marker)
        self.assertEqual(len(seen), 8)
        self.assertNotIn(g.TEACHER, jobs[-1].requires)
        self.assertIn("Native rollback changed", p.source())


if __name__ == "__main__":
    unittest.main()
