"""Fresh paired decisions under two wordings, followed by independent tool rollouts."""

import random
import sys
from functools import cache
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import dense_compare_fit as fit
from binding_portable import checksum
from skills_probe import digest
from width_study import read

c = fit.c
t, j, s = c.t, c.j, c.s
e, a = t.e, t.a
SCRIPT = Path(__file__)
ROOT = c.ROOT / "trial"
WIDE = "parent"
HELD = "fresh"
TOOLS = t.TOOLS
ORDER = (WIDE, c.BASE, *c.MODES, c.RESET)
KINDS = ("original", "reworded")


@cache
def cases():
    rng = random.Random(6651743)
    past = [s.cases()[0], a.cases()[0]]
    names = rng.sample(
        sorted(
            {f"Bay{k}" for k in range(100, 1000)} - {v for b in past for v in b.TOPICS}
        ),
        48,
    )
    cards = rng.sample(
        sorted(
            {str(k) for k in range(100, 1000)}
            - {v[-4:-1] for b in past for v in b.CARDS}
        ),
        48,
    )
    dates = [f"{y}-{m:02}" for y in range(1991, 1995) for m in range(1, 13)]
    rng.shuffle(dates)
    if any(set(dates) & set(b.MONTHS.values()) for b in past):
        raise ValueError("Prior dates")
    ids = rng.sample(range(1000, 5000), 48)
    book = SimpleNamespace(
        TOPICS=names,
        MONTHS=dict(zip(names, dates, strict=True)),
        CARDS=[
            f"{name} exhibit. Sample month {when}. Catalog card {code}."
            for name, when, code in zip(names, dates, cards, strict=True)
        ],
    )
    rows = {k: [] for k in KINDS}
    for i in range(24):
        z = i * 2
        name, other = names[z : z + 2]
        date, wrong = dates[z : z + 2]
        threshold = round(6.4 + i % 6 * 0.2, 1)
        delta = (0.1, 0.3, 0.4, 0.5)[i // 6]
        lo, hi = round(threshold - delta, 1), round(threshold + delta, 1)
        for flip, above in product((0, 1), (True, False)):
            v, u = (hi, lo) if flip else (lo, hi)
            cat = {
                date: {"magnitude": v, "id": f"sim{ids[z]}"},
                wrong: {"magnitude": u, "id": f"sim{ids[z + 1]}"},
            }
            op = "at least" if above else "less than"
            verb = "reach or exceed" if above else "fall below"
            questions = (
                f"Consult the {name} exhibit's sampling month. Did the largest worldwide earthquake that month measure {op} {threshold}?",
                f"In the month recorded for {name}, did the magnitude of the strongest earthquake worldwide {verb} {threshold}?",
            )
            for kind, text in zip(KINDS, questions, strict=True):
                q = {
                    "name": name,
                    "above": above,
                    "threshold": threshold,
                    "card": cards[z],
                    "month": date,
                    "need": "web",
                    "observation": wrong,
                    "others": [name, other][:: 1 - 2 * (i % 2)],
                    "q": text,
                }
                system, user = a.g.h.x.render(q, [("web", date)], cat, book)
                end = "Lookups remaining: 1. Next action?"
                if not user.endswith(end):
                    raise ValueError("Wrong remaining count")
                user = (
                    user[: -len(end)]
                    + f"Lookups remaining: {(i // 2) % 2}. Next action?"
                )
                rows[kind].append(((i + 48, flip, above), q, cat, (system, user)))
    order = rng.sample(range(s.N), s.N)
    panel = [rows[k][i] for k in KINDS for i in order]
    if len({r[-1] for r in panel}) != 2 * s.N:
        raise ValueError("Duplicated comparisons")
    return book, panel


def marker(m, task=HELD):
    if (
        m not in ORDER
        or task not in (HELD, TOOLS)
        or task == TOOLS
        and m in (WIDE, c.BASE)
    ):
        raise ValueError("Unexpected comparison task")
    return ROOT / (m + "-" + task + ".json")


def deployment(m):
    if m == WIDE:
        return j.WIDE, t.prior.pin(j.WIDE, t.u.PACK), t.f.compact_paths(j.WIDE)
    return c.W, c.identity(m), (c.model(m), t.f.compact_paths(c.W)[1])


def config(m, task):
    w, weights, _ = deployment(m)
    return {
        **t.prior.tool_config(w, t.u.PACK),
        **weights,
        "role": "comparison-" + marker(m, task).stem,
        "gain": read(c.READY)["digest"],
        "driver": checksum(SCRIPT),
        "source": digest(cases()[1]),
    }


def checked(m, file=None):
    doc = j.c.load(file or marker(m), config(m, HELD))
    if (
        len(doc["lengths"]) != 2 * s.N
        or not 0 < min(doc["lengths"]) <= max(doc["lengths"]) <= 512
        or not 0 < doc["seconds"] < 1800
        or not 0 < sum(doc["buffers"].values()) < 100000
    ):
        raise ValueError("Missing evaluation cost or cases")
    if m != WIDE:
        old = read(marker(WIDE))["data"]
        if old["lengths"] != doc["lengths"]:
            raise ValueError("Different paired histories")
    if m == c.RESET and doc["replies"] != checked(c.BASE)[1]["replies"]:
        raise ValueError("Original decisions changed")
    rows = cases()[1]
    if len(doc["replies"]) != len(rows):
        raise ValueError("Incomplete decision panel")
    return [
        t.evaluate(rows[i : i + s.N], doc["replies"][i : i + s.N]) for i in (0, s.N)
    ], doc


def run(m):
    dest = marker(m)
    if dest.is_file():
        return checked(m)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config(m, HELD)
    book, rows = cases()
    w, _, files = deployment(m)
    a.verify(cfg, files)
    log = dest.with_suffix(".log")
    model, adapter = files
    slots = cfg["batch"]
    with (
        log.open("w") as stream,
        e.server(
            model,
            str(t.search.c.m.runtime.SERVER),
            slots=slots,
            log=stream,
            context_per_slot=e.pr.CONTEXT,
            show_buffers=True,
            adapter=adapter,
        ) as client,
    ):
        e.pr.check_template(client)
        t.search.criterion.verify_adapter(client, adapter)
        student = e.Student(client, "direct", slots)
        prompts = [r[-1] for r in rows]
        replies = [
            [*e.parse(text, done, book), n]
            for text, n, done in student.generate(prompts, t.d.LIMIT)
        ]
        lengths = [len(student.engine.ids[p]) for p in prompts]
    data = {
        "replies": replies,
        "lengths": lengths,
        "seconds": sum(z[-1] for z in student.engine.calls),
        "buffers": t.search.criterion.t.budgets(
            log.read_text(errors="replace"), w, adapter=True
        ),
    }
    a.verify(cfg, files)
    j.c.save(dest, cfg, data, lambda path: checked(m, path))
    print("Verified fresh comparison", m, [v for v, _ in checked(m)[0]], flush=True)


def tool_checked(m, file=None):
    if m in (WIDE, c.BASE):
        return t.tool_checked(j.WIDE if m == WIDE else c.W, t.f.ORIGINAL)
    doc = read(file or marker(m, TOOLS))
    scores = t.prior.base.s.t.groups(doc, config(m, TOOLS))
    if m == c.RESET:
        expected, old = tool_checked(c.BASE)
        replay = t.prior.base.s.t.replay
        if scores != expected or replay(old, "direct") != replay(doc, "direct"):
            raise ValueError("Changed original search trajectories")
    return scores, doc


def tools(m):
    dest = marker(m, TOOLS)
    if dest.is_file():
        return tool_checked(m)
    checked(c.RESET)
    w, _, (model, adapter) = deployment(m)

    def setup(_k, _task):
        cfg = config(m, TOOLS)
        if checksum(adapter) != cfg["adapter"]:
            raise ValueError("Wrong adapter")
        return cfg

    def check(_k, _task, tmp):
        return tool_checked(m, tmp)[0]

    t.prior.base.s.t.evaluate(w, t.prior.TOOLS, model, dest, adapter, setup, check)


def jobs():
    from campaign import Work

    for task, labels in ((HELD, ORDER), (TOOLS, (*c.MODES, c.RESET))):
        for m in labels:
            deps = [c.READY, c.marker(c.RESET)]
            if task == HELD and m != WIDE:
                deps.append(marker(WIDE))
            if task == TOOLS:
                deps.extend([marker(c.RESET), t.original(c.W)])
            if m == c.RESET:
                deps.extend(marker(k, task) for k in labels[:-1])
            yield Work(
                "compare-" + marker(m, task).stem,
                marker(m, task),
                (*j.c.d.job().command[:-2], SCRIPT.name, task, m),
                tuple(deps),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        task, m = sys.argv[1:]
        marker(m, task)
        (run if task == HELD else tools)(m)
