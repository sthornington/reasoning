"""Preserve the failed Reverse replay and test cache dependence on fresh servers."""

from functools import partial
from pathlib import Path

import dense_route_identity as a
from binding_portable import checksum
from dense_channel_report import table
from followups import row

e, d, w = a.e, a.d, a.b.REVERSE
SCRIPT = Path(__file__)
FAILED = a.marker(w).with_suffix(".pending")
ROOT = a.ROOT / "cache"
DONE = ROOT / "audit.json"
MODES = ("original", "fresh", "uncached")


def evaluate(data, rows):
    outputs = data["replies"]
    lengths = data["lengths"]
    if (
        set(outputs) != set(a.ORDER)
        or set(lengths) != set(a.ARMS)
        or any(len(seq) != 48 or min(seq) <= 0 for seq in lengths.values())
        or any(lengths["target" + z] != lengths["other" + z] for z in "01")
        or not 0 < data["seconds"] < 3600
        or not 0 < sum(data["buffers"].values()) < 1e6
    ):
        raise ValueError("Incomplete comparison")
    scores = {}
    for label, actions in outputs.items():
        scores[label] = {
            k
            for (k, q, cat, _), act in zip(rows, actions, strict=True)
            if a.classify(q, act, cat)[-1]
        }
    first, second = scores["target0"], scores["again"]
    return [
        changed(outputs["target0"], outputs["again"]),
        len(first),
        len(second),
        len(second - first),
        len(first - second),
    ]


def changed(left, right):
    return sum(x != y for x, y in zip(left, right, strict=True))


def source():
    cfg, files, book, rows = a.setup(w)
    original = a.j.c.load(FAILED, cfg)
    if not evaluate(original, rows)[0]:
        raise ValueError("No failed repetition")
    info = {
        "trial": cfg,
        "failed": checksum(FAILED),
        "code": checksum(SCRIPT),
        "excluded": True,
    }
    return info, files, book, rows, original


def checked(file=DONE):
    cfg, _, _, rows, original = source()
    tests = a.j.c.load(file, cfg)
    if set(tests) != set(MODES[1:]):
        raise ValueError("Missing cache control")
    result = []
    for mode, data in {"original": original, **tests}.items():
        if data["lengths"] != original["lengths"]:
            raise ValueError("Different lengths")
        diffs = sum(
            changed(original["replies"][k], data["replies"][k]) for k in a.ORDER
        )
        result.append(row(mode, *evaluate(data, rows), diffs, f"{data['seconds']:.2f}"))
    return result


def collect(ref, files, book, rows, mode):
    model, edit = files
    slots = ref["batch"]
    log = ROOT / (mode + ".log")
    with (
        log.open("w") as stream,
        e.server(
            model,
            str(d.search.c.m.runtime.SERVER),
            slots=slots,
            log=stream,
            context_per_slot=e.pr.CONTEXT,
            show_buffers=True,
            adapter=edit,
        ) as client,
    ):
        e.pr.check_template(client)
        d.search.criterion.verify_adapter(client, edit)
        student = e.Student(client, "direct", slots)
        if mode == "uncached":
            student.engine.complete = partial(
                student.engine.complete, cache_prompt=False
            )
        replies, lengths = {}, {}
        for k in a.ORDER:
            arm = k if k != "again" else "target0"
            group = [ps[arm] for *_, ps in rows]
            replies[k] = [
                [*e.parse(text, done, book), n]
                for text, n, done in student.generate(group, d.LIMIT)
            ]
            lengths[arm] = [len(student.engine.ids[p]) for p in group]
    return {
        "replies": replies,
        "lengths": lengths,
        "seconds": sum(x[-1] for x in student.engine.calls),
        "buffers": d.search.criterion.t.budgets(
            log.read_text(errors="replace"), w, adapter=True
        ),
    }


def run():
    if DONE.exists():
        return checked()
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg, files, book, rows, _ = source()
    ref = cfg["trial"]["reference"]
    a.verify(ref, files)
    tests = {m: collect(ref, files, book, rows, m) for m in MODES[1:]}
    a.verify(ref, files)
    a.j.c.save(DONE, cfg, tests, checked)
    print("Reverse excluded. Cache audit", checked(), flush=True)


def jobs():
    from campaign import Work

    for task in a.jobs():
        if task.marker != a.marker(w) or task.marker.exists() or not FAILED.exists():
            yield task
            continue
        # The original marker stays absent. Preserve the failed run in place.
        yield Work(
            task.key, DONE, (*task.command[:-2], SCRIPT.name), (*task.requires, FAILED)
        )


def report():
    if not DONE.exists():
        return []
    return [
        "**Reverse failed the repeated lookup check.** [Audit](ACTIVATIONS.md#does-the-repeated-reply-depend-on-the-server-cache). We excluded it from the comparison. Each run compared the first and last batches of 48 identical prompts. Changed counts any differing parsed reply or length. First and Last count correct answers with both citations. Different counts differences from the original across all 336 actions. Fresh starts a new server with the original settings. Uncached starts another and disables prompt caching on each request.",
        "",
        *table("Run/Changed/First/Last/Gained/Lost/Different/Seconds", checked(), 1),
    ]


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
