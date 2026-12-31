"""Independent, reloaded short-history and complete autonomous tool decisions."""

import sys
from pathlib import Path

import dense_joint_compact_trial as prior
import dense_recall_fit as f
from binding_portable import checksum
from width_study import read

s, j, u = f.s, f.j, f.u
a = s.a
d, e, search = a.d, a.e, a.d.search
SCRIPT = Path(__file__)
ROOT = f.ROOT / "trial"
HELD, TOOLS = ("held", "tools")


def marker(w, m, mode=HELD):
    if mode not in (HELD, TOOLS):
        raise ValueError("Unknown task")
    return ROOT / (f.key(w, m) + "-" + mode + ".json")


def identities(w, m):
    f.key(w, m)
    if m in (f.ORIGINAL, f.RESET):
        return prior.pin(w, u.PACK)
    info = j.c.load(f.DONE, f.config())[f.key(w, m)]
    return {k: v for k, v in info.items() if k != "errors"}


def config(w, m, mode):
    ref = prior.tool_config(w, u.PACK)
    files = identities(w, m)
    if ref["model"] != files["model"]:
        raise ValueError("Changed compact base")
    return {
        **ref,
        **files,
        "role": "short-" + marker(w, m, mode).stem,
        "short_driver": checksum(SCRIPT),
        "training": read(f.DONE)["digest"],
        "short_inputs": read(s.READY)["digest"],
        "evaluation": mode,
    }


def evaluate(rows, actions):
    counts = [0] * 5
    solved = set()
    if len(rows) != s.N or len({k for k, *_ in rows}) != s.N:
        raise ValueError("Invalid test split")
    for (key, q, cat, _), z in zip(rows, actions, strict=True):
        if key[0] < s.N // 4:
            raise ValueError("Training example in test")
        result = a.classify(q, z, cat)
        counts = [v + j for v, j in zip(counts, result, strict=True)]
        if result[-1]:
            solved.add(key)
    return [*counts, *a.paired(solved)], solved


def held_checked(w, m, file=None):
    doc = j.c.load(file or marker(w, m), config(w, m, HELD))
    if not 0 < doc["seconds"] < 3600 or not 0 < sum(doc["buffers"].values()) < 1e6:
        raise ValueError("Missing run cost")
    n = s.N * len(s.ORDER)
    ids = s.checked()[n : 2 * n : len(s.ORDER)]
    if doc["lengths"] != list(map(len, ids)):
        raise ValueError("Changed short prompts")
    if m == f.RESET:
        old = held_checked(w, f.ORIGINAL)[2]
        if old["replies"] != doc["replies"]:
            raise ValueError("Changed short decisions on rollback")
    return *evaluate(s.cases()[1][s.N :], doc["replies"]), doc


def held(w, m):
    dest = marker(w, m)
    if dest.exists():
        return held_checked(w, m)
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config(w, m, HELD)
    book, all_rows = s.cases()
    prompts = [ps["short"] for *_, ps in all_rows[s.N :]]
    model, edit = f.files(w, m)
    a.verify(cfg, (model, edit))
    log = dest.with_suffix(".log")
    slots = cfg["batch"]
    with (
        log.open("w") as stream,
        e.server(
            model,
            str(search.c.m.runtime.SERVER),
            slots=slots,
            log=stream,
            context_per_slot=e.pr.CONTEXT,
            show_buffers=True,
            adapter=edit,
        ) as client,
    ):
        e.pr.check_template(client)
        search.criterion.verify_adapter(client, edit)
        student = e.Student(client, "direct", slots)
        replies = [
            [*e.parse(text, done, book), n]
            for text, n, done in student.generate(prompts, d.LIMIT)
        ]
        lengths = [len(student.engine.ids[p]) for p in prompts]
    data = {
        "replies": replies,
        "lengths": lengths,
        "seconds": sum(z[-1] for z in student.engine.calls),
        "buffers": search.criterion.t.budgets(
            log.read_text(errors="replace"), w, adapter=True
        ),
    }
    a.verify(cfg, (model, edit))
    j.c.save(dest, cfg, data, lambda path: held_checked(w, m, path))
    print(
        "Verified fresh replies",
        w,
        m,
        evaluate(all_rows[s.N :], replies)[0],
        flush=True,
    )


def original(w):
    return prior.stage().tool_marker(w, u.PACK)


def tool_checked(w, m, file=None):
    if m == f.ORIGINAL:
        return prior.tool_checked(w, u.PACK), read(original(w))
    doc = read(file or marker(w, m, TOOLS))
    result = prior.base.s.t.groups(doc, config(w, m, TOOLS))
    if m == f.RESET:
        scores, old = tool_checked(w, f.ORIGINAL)
        replay = prior.base.s.t.replay
        if scores != result or replay(old, "direct") != replay(doc, "direct"):
            raise ValueError("Changed autonomous histories on rollback")
    return result, doc


def tools(w, m):
    dest = marker(w, m, TOOLS)
    if dest.exists():
        return tool_checked(w, m)
    held_checked(w, f.RESET)
    model, edit = f.files(w, m)

    def setup(_k, _task):
        cfg = config(w, m, TOOLS)
        if checksum(edit) != cfg["adapter"]:
            raise ValueError("Wrong export")
        return cfg

    def verify(_k, _task, tmp):
        return tool_checked(w, m, tmp)[0]

    prior.base.s.t.evaluate(w, prior.TOOLS, model, dest, edit, setup, verify)


def jobs():
    from campaign import Work

    yield f.job()
    gpu = (*j.c.d.job().command[:-2], SCRIPT.name)
    for mode in (HELD, TOOLS):
        for w in (j.NARROW, j.WIDE):
            labels = ((f.ORIGINAL,) if mode == HELD else ()) + f.arms(w) + (f.RESET,)
            for m in labels:
                deps = [s.READY, f.DONE, u.DONE]
                if mode == TOOLS:
                    deps.extend((marker(w, f.RESET), original(w)))
                elif m != f.ORIGINAL:
                    deps.append(marker(w, f.ORIGINAL))
                if m == f.RESET:
                    deps.extend(marker(w, k, mode) for k in f.arms(w))
                yield Work(
                    "distill-" + marker(w, m, mode).stem,
                    marker(w, m, mode),
                    (*gpu, mode, w, m),
                    tuple(deps),
                )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        task, w, m = sys.argv[1:]
        if task == HELD:
            held(w, m)
        elif task == TOOLS and m != f.ORIGINAL:
            tools(w, m)
        else:
            raise ValueError("Unknown trial")
