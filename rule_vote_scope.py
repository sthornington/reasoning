"""Independent generation on an existing seven-domain panel and interactive games."""

import sys
from time import monotonic

import portable_reasoning as port
import reasoning_guard as guard
import rule_vote_bits_trial as t
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

b, v, r = t.b, t.v, t.r
fin = b.fin
ROOT = v.ROOT / "scope"
ORIGINAL = v.s.PARENT
ORDER = (
    ORIGINAL,
    v.PARENT,
    v.GUIDED,
    *r.ARMS,
    v.SHUFFLE,
    v.FFN,
    v.TABLE,
    r.reset,
    v.reset,
    v.s.reset,
    *t.inside.ARMS,
    t.inside.reset,
)
RESTORE = {
    v.s.reset: ORIGINAL,
    v.reset: v.PARENT,
    r.reset: v.GUIDED,
    t.inside.reset: v.GUIDED,
}
KINDS = ("balance", "order", "grid", "logic", "riddle", "rule", "evidence")


LONG = (
    ORIGINAL,
    v.PARENT,
    v.GUIDED,
    *r.ARMS,
    r.reset,
    v.reset,
    v.s.reset,
    *t.inside.ARMS,
    t.inside.reset,
)


def marker(k, mode="direct"):
    if mode not in guard.MODES or k not in (ORDER if mode == "direct" else LONG):
        raise ValueError("Unknown model")
    return (ROOT if mode == "direct" else ROOT / mode) / (k + ".json")


def reference(mode):
    return guard.ROOT / "teacher" / (mode + ".json")


def teacher(mode):
    doc = read(reference(mode))
    return score(doc, guard.expected_id("teacher"), mode)


def score(doc, identity, mode):
    answers, pairs, groups = guard.validate(doc, identity, mode)
    if set(groups) != set(KINDS) or any(len(g) != 16 for g in groups.values()):
        raise ValueError("Different problem families")
    hits = {k: {key for key in groups[k] if pairs[key]} for k in KINDS}
    hits["games"] = {g["uid"] for g in doc["games"] if g["correct"]}
    hits["unaided"] = set.union(*(hits[k] for k in KINDS[:-1]))
    hits["answers"] = {uid for uid, value in answers.items() if value}
    return hits


def files(k):
    return b.files(v.s, k) if k in (ORIGINAL, v.PARENT, v.s.reset) else t.files(k)


def config(k, mode="direct"):
    marker(k, mode)
    prior = b.cfg(k, "direct") if k in (ORIGINAL, v.PARENT, v.s.reset) else t.cfg(k)
    return {
        "version": 1,
        "arm": k,
        "model": prior["model"],
        "adapter": prior["adapter"],
        "runtime": prior["runtime"],
        "slots": port.BATCH,
        "tokens": port.PINNED,
        "mode": mode,
        "teacher": {m: digest(read(reference(m))) for m in guard.MODES},
    }


def checked(k, file=None, mode="direct"):
    doc = read(file or marker(k, mode))
    data = doc["data"]
    cfg = config(k, mode)
    if (
        doc["config"] != cfg
        or doc["digest"] != digest(data)
        or not 0 < data["seconds"] < float("inf")
    ):
        raise ValueError("Different generation")
    fin.station.validate_buffers(data["buffers"])
    record = data["record"]
    hits = score(record, digest(cfg), mode)
    games = record["games"]
    for g, (buttons, mapping, target) in zip(games, guard.layouts(), strict=True):
        answer = "".join(buttons[mapping.index(t)] for t in target)
        if g["correct"] != bool(
            len(g["moves"]) == 2 and g["done"] and g.get("final") == answer
        ):
            raise ValueError("Game outcome inconsistent with reply")
    if k in RESTORE:
        parent = RESTORE[k]
        checked(parent, mode=mode)
        old = read(marker(parent, mode))["data"]
        if old["record"]["rows"] != record["rows"] or old["record"]["games"] != games:
            raise ValueError("Restored behavior differs")
    return hits


def generate(engine, identity, mode="direct"):
    record = guard.metadata(identity, mode)
    qs = guard.questions()
    limit = guard.MODES[mode]
    batch = guard.Batched(engine, port.BATCH)
    answers = batch.generate([(guard.DIRECT, q.prompt) for q in qs], limit)
    record["rows"] = []
    for q, (text, length, done) in zip(qs, answers, strict=True):
        pred = text.strip() if done else ""
        record["rows"].append(
            {
                "uid": q.uid,
                "domain": q.domain,
                "length": length,
                "done": done,
                "pred": pred,
                "correct": done and pred.casefold() == q.answer.casefold(),
            }
        )
    record["games"] = guard.play(
        batch, guard.layouts(), budget=limit, record_final=True
    )
    return record


def run(k, mode="direct"):
    cfg = config(k, mode)
    model, adapter = files(k)
    for m in guard.MODES:
        teacher(m)

    def verify():
        if (
            checksum(model) != cfg["model"]
            or checksum(adapter) != cfg["adapter"]
            or cfg != config(k, mode)
        ):
            raise ValueError("Changed files")

    verify()
    marker(k, mode).parent.mkdir(parents=True, exist_ok=True)
    log = marker(k, mode).with_suffix(".log")
    with (
        log.open("w") as stream,
        fin.e.server(
            model,
            str(fin.t.c.m.runtime.SERVER),
            slots=port.BATCH,
            log=stream,
            context_per_slot=port.CONTEXT,
            show_buffers=True,
            adapter=adapter,
        ) as client,
    ):
        fin.e.pr.check_template(client)
        fin.t.live.criterion.verify_adapter(client, adapter)
        engine = port.Portable(client, port.BATCH, mode)
        start = monotonic()
        record = generate(engine, digest(cfg), mode)
        seconds = monotonic() - start
    buffers = fin.t.live.criterion.t.budgets(
        log.read_text(errors="replace"), k, adapter=True
    )
    verify()
    tmp = marker(k, mode).with_suffix(".pending")
    data = {"record": record, "seconds": seconds, "buffers": buffers}
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    hits = checked(k, tmp, mode)
    tmp.replace(marker(k, mode))
    print("Scope", k, {a: len(z) for a, z in hits.items()}, flush=True)


def job(k, mode="direct"):
    from campaign import Work

    study = v.s if k in (ORIGINAL, v.PARENT, v.s.reset) else t.study(k)
    deps = [port.TOKENS, study.DONE, *(reference(m) for m in guard.MODES)]
    order = ORDER if mode == "direct" else LONG
    if mode != "direct":
        deps.extend([marker(k), marker(v.s.reset)])
    if k != ORIGINAL:
        deps.append(marker(order[order.index(k) - 1], mode))
    return Work(
        ("vote-scope-" if mode == "direct" else "vote-long-scope-") + k,
        marker(k, mode),
        (*b.t.d.pos.job().command[:-1], "rule_vote_scope.py", k, mode),
        tuple(deps),
    )


def jobs():
    for k in ORDER:
        yield job(k)


def sensitivity(doc):
    """Partition pairs whose ground truth changes. Unfinished replies cannot count as switches."""
    from collections import defaultdict

    groups = defaultdict(list)
    for q in guard.questions():
        groups[q.uid.rsplit("-", 1)[0]].append(q)
    pred = {x["uid"]: x for x in doc["rows"]}
    same = {k: 0 for k in KINDS}
    unfinished = 0
    for a, b_ in groups.values():
        if a.answer.casefold() == b_.answer.casefold() or a.domain != b_.domain:
            raise ValueError("Unmatched counterfactual")
        x, y = pred[a.uid], pred[b_.uid]
        if not x["done"] or not y["done"]:
            unfinished += 1
        elif x["pred"].strip().casefold() == y["pred"].strip().casefold():
            same[a.domain] += 1
    return [
        len(groups) - sum(same.values()) - unfinished,
        unfinished,
        sum(same.values()),
        *(same[k] for k in KINDS),
        sum(len(g["moves"]) == 2 for g in doc["games"]),
    ]


def report(mode="direct"):
    done = [
        k for k in (ORDER if mode == "direct" else LONG) if marker(k, mode).is_file()
    ]
    if not done:
        return []
    refs = {m: teacher(m) for m in guard.MODES}
    students = {k: checked(k, mode=mode) for k in done}
    rows = []
    details = []
    switches = []
    for k, h in [*((f"Teacher {m}", h) for m, h in refs.items()), *students.items()]:
        elapsed, buffers = "—", "—"
        if k in students:
            data = read(marker(k, mode))["data"]
            elapsed, buffers = (
                f"{data['seconds']:.1f}",
                f"{sum(data['buffers'].values()):,.2f}",
            )
            prior = RESTORE.get(
                k,
                r.PARENT
                if k in (*r.ARMS, *t.inside.ARMS)
                else (ORIGINAL if k in (ORIGINAL, v.PARENT) else v.PARENT),
            )
            for col in ("unaided", *KINDS, "games"):
                base = students[prior][col]
                now = h[col]
                details.append(
                    row(
                        k,
                        prior,
                        col,
                        len(now - base),
                        len(base - now),
                        *(
                            len(teacher_hits[col] - now)
                            for teacher_hits in refs.values()
                        ),
                    )
                )
        record = data["record"] if k in students else read(reference(k.split()[-1]))
        switches.append(row(k, *sensitivity(record)))
        rows.append(
            row(
                k,
                *(len(h[key]) for key in ("answers", "unaided", *KINDS, "games")),
                elapsed,
                buffers,
            )
        )
    return [
        (
            "### What did the smaller files retain outside the comparison task?"
            if mode == "direct"
            else "### Do the compressed models recover unaided reasoning with more time?"
        ),
        "",
        f"The [cross-task screen](ACTIVATIONS.md#does-lower-precision-preserve-unaided-pairs-and-play) reuses the earlier reasoning and game panel. Students have up to {guard.MODES[mode]} tokens per reply and the direct teacher has 24. The deliberating teacher has up to 768. Each paired task requires both answers. The first six domains form the unaided count. Evidence is supplied separately. Games require two distinct legal tests and the exact final order. MiB sums reported buffers and seconds cover batch generation and play.",
        "",
        "| Model | Answers /224 | Unaided /96 | Balance /16 | Order /16 | Grid /16 | Logic /16 | Riddle /16 | Rule /16 | Evidence /16 | Games /24 | Seconds | MiB |",
        "|---|" + "---:|" * 12,
        *rows,
        "",
        "All 112 pairs require different answers. Changed and Same count pairs with two completed replies. Missing means one or both replies did not finish. Domain columns break down Same. Two tests counts games reaching the final decision after two valid tests.",
        "",
        "| Model | Changed | Missing | Same | Balance | Order | Grid | Logic | Riddle | Rule | Evidence | Two tests /24 |",
        "|---|" + "---:|" * 11,
        *switches,
        "",
        "The final columns count teacher successes the student missed. A win elsewhere does not cancel a loss.",
        "",
        "| File | Reference | Domain | Won | Lost | Missed at 24 | Missed at 768 |",
        "|---|---|---|---:|---:|---:|---:|",
        *details,
        "",
    ]


if __name__ == "__main__":
    run(*sys.argv[1:])
