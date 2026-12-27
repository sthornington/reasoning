"""Read out decisions from fixed-length in-memory prefixes, with paired controls."""

from collections import defaultdict

from capped_answers import END, LIMIT
from cognition import DIRECT
from inquiry import write
from reasoning_guard import MODES, questions, validate
from skills_probe import digest

STEPS = (0, 96, 384)
OUTCOMES = ("right", "mate", "other", "cut")


def candidates():
    from matched_width import candidates as matched
    from trace_deploy import deployed

    return {**matched(), **deployed()}


def protocol(control, fp):
    validate(control, fp, "deliberating")
    if max(STEPS) + len(END) + LIMIT > MODES["deliberating"]:
        raise ValueError("Reply exceeds budget")
    return {
        "version": 1,
        "reference": digest(control),
        "model": fp,
        "steps": list(STEPS),
        "limit": LIMIT,
        "end": END,
    }


def groups(available, step):
    """Require two still-open generations, with distinct keys and changed answers."""
    by_domain = defaultdict(list)
    qs = questions()
    for a, b in zip(qs[::2], qs[1::2], strict=True):
        if (
            a.uid.rsplit("-", 1)[0] != b.uid.rsplit("-", 1)[0]
            or a.domain != b.domain
            or a.answer.casefold() == b.answer.casefold()
        ):
            raise ValueError("Invalid counterfactual pair")
        if min(available[a.uid], available[b.uid]) >= step:
            by_domain[a.domain].append((a, b))
    return by_domain


def design(available):
    for step in STEPS:
        for pairs in groups(available, step).values():
            for i, pair in enumerate(pairs):
                for side, q in enumerate(pair):
                    mate = pair[1 - side]
                    yield step, q, mate, "own", q
                    if step:
                        yield step, q, mate, "swap", mate
                        if len(pairs) > 1:
                            donor = pairs[(i + 1) % len(pairs)][side]
                            yield step, q, mate, "unrelated", donor


def score(pred, finished, q, mate):
    if not finished:
        return "cut"
    answer = pred.casefold()
    if answer == q.answer.casefold():
        return "right"
    if answer == mate.answer.casefold():
        return "mate"
    return "other"


class Capture:
    def __init__(self):
        self.prefix = {}

    def add(self, uid, tokens):
        if uid in self.prefix:
            raise ValueError("Duplicate working prefix")
        n = 0
        for step in STEPS[1:]:
            if len(tokens) < step or 35 in tokens[:step] or 2 in tokens[:step]:
                break
            n = step
        self.prefix[uid] = tokens[:n]

    def clear(self):
        self.prefix.clear()

    def replay(self, engine, direct, control, fp, path):
        try:
            spec = protocol(control, fp)
            available = {uid: len(seq) for uid, seq in self.prefix.items()}
            if set(available) != {q.uid for q in questions()}:
                raise ValueError("Missing working prefixes")
            jobs = list(design(available))
            rows = []
            for i in range(0, len(jobs), engine.slots):
                batch = jobs[i : i + engine.slots]
                prompts = [
                    engine.ids[DIRECT, q.prompt] + self.prefix[donor.uid][:step] + END
                    for step, q, _, _, donor in batch
                ]
                results = direct.complete(prompts, LIMIT)
                for job, result in zip(batch, results, strict=True):
                    step, q, mate, arm, donor = job
                    answer, _, done = direct.decode(result, LIMIT)
                    same = self.prefix[q.uid][:step] == self.prefix[donor.uid][:step]
                    rows.append(
                        [
                            step,
                            q.uid,
                            arm,
                            donor.uid,
                            same,
                            score(answer, done, q, mate),
                            len(result["tokens"]),
                        ]
                    )
                print("Readout", i + len(batch), "/", len(jobs), flush=True)
            payload = {"spec": spec, "available": available, "rows": rows}
            payload["checksum"] = digest((spec, available, rows))
            checked(payload, control, fp)
            write(path, payload)
        finally:
            self.clear()


def checked(data, control, fp):
    spec = protocol(control, fp)
    available, rows = data["available"], data["rows"]
    if data["spec"] != spec or data["checksum"] != digest((spec, available, rows)):
        raise ValueError("Changed readout")
    lengths = {r["uid"]: r["length"] for r in control["rows"]}
    if set(available) != set(lengths) or any(
        type(n) is not int or n not in STEPS or n > lengths[key]
        for key, n in available.items()
    ):
        raise ValueError("Impossible working length")
    index = {}
    for job, record in zip(design(available), rows, strict=True):
        step, q, _, arm, donor = job
        t, uid, kind, source, same, result, length = record
        if (
            (t, uid, kind, source) != (step, q.uid, arm, donor.uid)
            or type(same) is not bool
            or (arm == "own" and not same)
            or result not in OUTCOMES
            or type(length) is not int
            or not 1 <= length <= LIMIT
            or (result == "cut" and length != LIMIT)
        ):
            raise ValueError("Bad decision replay")
        index[t, uid, kind] = (result, same)
    return index
