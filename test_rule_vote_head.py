import io
import re
import struct
import unittest

import rule_vote_head as h


def encoded(tokens, text=b"YES"):
    return (
        struct.pack("<ii" + str(len(tokens)) + "i", len(tokens), len(text), *tokens)
        + text
    )


class ReadoutGeneration(unittest.TestCase):
    def test_new_records_and_answers(self):
        old = h.fin.cases() + h.u.cases()
        new = h.third()
        for pattern in (
            r"Station (\w+)\.",
            r"Card (\d+)\.",
            r"Sampling month ([0-9-]+)\.",
        ):

            def values(rows, pattern=pattern):
                return {
                    m for (_, prompt), _ in rows for m in re.findall(pattern, prompt)
                }

            self.assertEqual(len(values(new)), 48)
            self.assertFalse(values(old) & values(new))
        for (_, prompt), (answer, code, reading) in new:
            q = prompt.splitlines()[0]
            bound = float(q[:-1].split()[-1])
            expected = (
                float(reading) >= bound if "at least" in q else float(reading) < bound
            )
            self.assertEqual(expected, answer == "YES")
            self.assertIn(f"Card {code}.", prompt)
            self.assertIn(f" {reading}.", prompt)

    def test_citation_and_group(self):
        for panel in h.PANELS:
            replies = [[" ".join(gold), 14, True] for _, gold in h.cases(panel)]
            self.assertEqual(h.metrics(panel, replies)[1], set(range(72)))
            for j in (0, -1):
                replies[j][0] = replies[j][0][:4] + "000 " + replies[j][0].split()[-1]
            hits, groups = h.metrics(panel, replies)
            self.assertEqual(len(hits), len(replies) - 2)
            self.assertEqual(groups, set(range(1, 71)))

    def test_parse_rejects_invalid_alternatives_and_rollback(self):
        y = encoded([h.v.YES, 2])
        n = encoded([h.v.NO, 2], b"NO")
        group = y + n + y
        sample = group * (864 + 24)
        parsed = h.parse(io.BytesIO(sample), "independent")
        self.assertEqual(len(parsed), 864)
        self.assertEqual(parsed[0][1], [[h.v.NO, 2], "NO"])
        for data in [
            sample + b" ",
            sample[: -len(group)] + 3 * n,
            encoded([31, 2]) + n + y,
            y + n + encoded([h.v.YES, 2], b"YES 42"),
        ]:
            self.assertRaises(ValueError, h.parse, io.BytesIO(data), "independent")
        for ids in ([1, 2, 3], [1, 3], [131072, 2], [1] * 25):
            self.assertRaises(ValueError, h.read_reply, io.BytesIO(encoded(ids)))

    def test_dependencies(self):
        import campaign

        queue = list(campaign.plan())
        keys = [j.key for j in queue]
        for job in (*h.jobs(), h.teacher_job()):
            self.assertEqual(keys.count(job.key), 1)
            self.assertEqual(job, queue[keys.index(job.key)])
        self.assertLess(
            keys.index("vote-head-independent"), keys.index("vote-head-third")
        )
        self.assertIn(h.marker("third"), h.teacher_job().requires)
        self.assertIn(h.u.marker("teacher", "deliberating"), h.teacher_job().requires)

    def test_pairing(self):
        for panel, n in h.PANELS.items():
            self.assertEqual(h.paired(panel, set(), set(range(n))), (1, 0, 1.0))
            self.assertEqual(h.paired(panel, {0}, {n}), (1, 1, 1.0))
            self.assertEqual(h.paired(panel, set(), {0, n, 2 * n}), (3, 0, 0.25))
            self.assertRaises(ValueError, h.paired, panel, set(), {24 * n})
