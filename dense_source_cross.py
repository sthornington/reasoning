"""Exchange only the first parsed action. Re-execute its tool call and finish freely."""

import sys
from pathlib import Path

import dense_source_trial as trial
from binding_portable import checksum
from width_study import read

t, pack = trial.t, trial.pack
v = t.v.t
g = v.search.c.g
C, X, D = ARMS = (pack.BASE, trial.m.TWO, "dual")
PAIRS = ((C, C), (X, X), (X, C), (C, X), (D, D), (X, D), (C, D), (D, X), (D, C))
ROOT = trial.ROOT / "first-action"


def marker(opener, finisher):
    if (opener, finisher) not in PAIRS:
        raise ValueError("Unknown crossing")
    return ROOT / (opener + "-" + finisher + ".json")


def original(arm):
    if arm == X:
        return trial.marker(X, t.TOOLS)
    if arm in (C, D):
        return t.marker(C if arm == C else t.RESET, t.TOOLS)
    raise ValueError("Unknown origin")


def configuration(arm):
    if arm == X:
        return trial.catalog(X)
    return t.catalog(C if arm == C else t.RESET)


def parents(opener, finisher):
    marker(opener, finisher)
    docs = {}
    for arm in dict.fromkeys((opener, finisher)):
        doc = read(original(arm))
        v.groups(doc, configuration(arm))
        docs[arm] = doc
    cfg = {
        **docs[finisher]["config"],
        "role": "first-action-" + opener + "-" + finisher,
        "opener": docs[opener]["digest"],
        "finisher": docs[finisher]["digest"],
        "exchange": checksum(Path(__file__)),
        "collector": checksum(Path(v.search.__file__)),
        "environment": checksum(Path(g.e.__file__)),
    }
    return cfg, v.replay(docs[opener], "direct"), v.replay(docs[finisher], "direct")


def response(action, book):
    kind, key, n = action
    if type(n) is not int or not 0 <= n <= 24:
        raise ValueError("Invalid budget")
    text = {
        "facts": "FACT " + key,
        "web": "WEB " + key,
        "answer": key,
        "invalid": "",
        "cutoff": "",
    }[kind]
    done = kind != "cutoff"
    if g.e.parse(text, done, book) != [kind, key]:
        raise ValueError("Cannot replay parsed action")
    return text, n, done


def openings(bench, donor, recipient):
    catalog = read(g.h.x.h.SNAPSHOT)
    prompts, answers, expected = [], [], []
    for q, a, b in zip(bench.panel(), donor, recipient, strict=True):
        if a["uid"] != q["uid"] or b["uid"] != q["uid"]:
            raise ValueError("Crossed episodes")
        prompts.append(bench.render(q, [], catalog, bench.book))
        answers.append(response(a["actions"][0], bench.book))
        expected.append(b["actions"][0])
    return prompts, answers, expected


def factory(donors, recipients):
    order = iter(zip((g.t.task, g), donors, recipients, strict=True))

    class Cross(g.e.Student):
        def __init__(self, client, mode, slots):
            super().__init__(client, mode, slots)
            self.bench, a, b = next(order)
            self.pending = openings(self.bench, a, b)

        def generate(self, requests, limit):
            actual = super().generate(requests, limit)
            if self.pending is None:
                return actual
            prompts, answers, expected = self.pending
            results = [
                [*g.e.parse(text, done, self.bench.book), n] for text, n, done in actual
            ]
            if limit != 24 or requests != prompts or expected != results:
                raise ValueError("Finisher opening drift")
            self.pending = None
            return answers

    return Cross


def confirm(donors, crossed, diagonal):
    if diagonal and donors != crossed:
        raise ValueError("Self-replay changed an episode")
    for a, b in zip(donors, crossed, strict=True):
        for orig, rec in zip(a, b, strict=True):
            first = orig["actions"][0]
            if orig["uid"] != rec["uid"] or first != rec["actions"][0]:
                raise ValueError("Changed initial action")
            if (first[0] in ("facts", "web")) != (len(rec["actions"]) > 1):
                raise ValueError("Changed termination")


def checked(opener, finisher, file=None):
    cfg, donors, _ = parents(opener, finisher)
    doc = read(file or marker(opener, finisher))
    hits = v.groups(doc, cfg)
    confirm(donors, v.replay(doc, "direct"), opener == finisher)
    return hits, doc


def run(opener, finisher):
    dst = marker(opener, finisher)
    if dst.exists():
        return checked(opener, finisher)
    dst.parent.mkdir(parents=True, exist_ok=True)
    cfg, a, b = parents(opener, finisher)
    model, adapter = t.paths(t.RESET) if finisher == D else pack.paths(finisher)
    if checksum(model) != cfg["model"]:
        raise ValueError("Finisher mismatch")
    result = v.search.collect(
        cfg["role"],
        "direct",
        model,
        cfg,
        adapter,
        dst.with_suffix(".log"),
        student_factory=factory(a, b),
    )

    def validate(p):
        hits, _ = checked(opener, finisher, p)
        print(
            "Verified first action",
            opener,
            finisher,
            {key: len(val) for key, val in hits.items()},
            flush=True,
        )

    trial.c.save(dst, cfg, result, validate)


def jobs():
    from campaign import Work

    cmd = (*trial.m.rank.g.c.d.job().command[:-2], "dense_source_cross.py")
    for a, b in PAIRS:
        needs = [original(a), original(b), trial.marker(trial.RESET, t.TOOLS)]
        if a != b:
            needs += [marker(a, a), marker(b, b)]
        yield Work(
            "source-cross-" + a + "-" + b,
            marker(a, b),
            (*cmd, a, b),
            tuple(dict.fromkeys(needs)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
