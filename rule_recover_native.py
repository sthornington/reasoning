"""Use the intact student's own verified work on the existing training questions only."""

import rule_recover_steps as steps
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

fit, live, m = steps.fit, steps.live, steps.m
lessons = fit.lessons
SKILLS = {"arithmetic": 4, "ordering": 6}
DONE = steps.ROOT / "native.json"


def job():
    from campaign import Work

    return Work(
        "rule-recover-native",
        DONE,
        (
            *steps.trial.t.job(steps.BASE, "fresh").command[:-3],
            "rule_recover_native.py",
        ),
        (lessons.DONE,),
    )


def config():
    _, info = m.layer_trial.file_info(m.layer_trial.INTACT)
    return {
        "version": 1,
        "model": info["sha256"],
        "adapter": None,
        "engine": checksum(m.layer_trial.runtime.SERVER),
        "original": digest(read(lessons.DONE)),
        "skills": SKILLS,
        "batch": live.BATCH,
        "limit": live.BUDGET,
    }


def examples(data):
    return [
        rec
        for j in SKILLS.values()
        for _, reasoning in data
        for rec in reasoning[j : j + 2]
    ]


def accepted(ids, reply, gold):
    if (
        not reply.done
        or reply.text != gold
        or reply.state != "closed"
        or not ids
        or ids[-1] != 2
        or ids.count(2) != 1
        or ids.count(35) != 1
        or len(ids) != reply.tokens
        or len(ids) > live.BUDGET
    ):
        return None
    end = ids.index(35)
    if end < 2 or end >= live.reserve.CAP or 34 in ids:
        return None
    return ids[:end]


def paired(traces, count):
    if len(traces) != 2 * count * len(SKILLS):
        raise ValueError("Incomplete capture")
    kept = {}
    for i, skill in enumerate(SKILLS):
        group = traces[2 * i * count : 2 * (i + 1) * count]
        keep = {}
        for j in range(count):
            pair = group[j * 2 : j * 2 + 2]
            for ids in pair:
                if ids is not None and (
                    not 2 <= len(ids) < live.reserve.CAP
                    or any(
                        type(x) is not int or x in (2, 34, 35) or not 0 <= x < 131072
                        for x in ids
                    )
                ):
                    raise ValueError("Broken native calculation")
            if None not in pair:
                keep[j] = pair
        kept[skill] = keep
    return kept


def checked():
    doc = read(DONE)
    if doc["config"] != config() or digest(doc["work"]) != doc["digest"]:
        raise ValueError("Changed donor traces")
    return paired(doc["work"], lessons.STEPS)


def replace(data, kept, skills):
    """Use both verified sides or neither. Preserve even the answer tokenization."""
    schedule = []
    for j, (commands, group) in enumerate(data):
        block = list(group)
        for skill in skills:
            idx = SKILLS[skill]
            if j not in kept[skill]:
                continue
            for offset, work in enumerate(kept[skill][j]):
                prompt, target = group[idx + offset]
                _, tail = lessons.work.split(target)
                revised = work + [35] + tail
                if (
                    len(revised) > live.BUDGET
                    or lessons.work.split(revised)[1] != tail
                    or len(prompt) + len(revised) >= live.pr.CONTEXT
                ):
                    raise ValueError("Training response changed")
                block[idx + offset] = [prompt, revised]
        schedule.append([commands, block])
    return schedule


def run():
    data = lessons.checked(True)
    cfg = config()
    src, _ = m.layer_trial.file_info(m.layer_trial.INTACT)
    items = examples(data)
    truth = [
        r[2]
        for name in SKILLS
        for rows, _ in lessons.states.lessons()[: lessons.STEPS]
        for r in rows[SKILLS[name] - 4 : SKILLS[name] - 2]
    ]
    if len(items) != len(truth) or len({tuple(p) for p, _ in items}) != len(items):
        raise ValueError("Unmatched questions")
    saved = []
    with steps.server(src, None, DONE.with_suffix(".log"), cfg) as engine:
        direct = live.pr.Portable(engine.client, live.BATCH, "direct")
        for j in range(0, len(items), live.BATCH):
            traces = []
            batch = items[j : j + live.BATCH]
            replies = live.reserve.generate(
                engine, direct, [p for p, _ in batch], traces=traces
            )
            for (p, target), trace, reply, gold in zip(
                batch, traces, replies, truth[j : j + live.BATCH], strict=True
            ):
                _, tail = lessons.work.split(target)
                if (
                    p[-1] != 34
                    or engine.client.request("/detokenize", {"tokens": tail[:-1]})[
                        "content"
                    ].strip()
                    != gold
                ):
                    raise ValueError("Training label mismatch")
                saved.append(accepted(trace, reply, gold))
            print("Captured", len(saved), sum(x is not None for x in saved), flush=True)
    groups = paired(saved, len(data))
    replace(data, groups, tuple(SKILLS))
    if cfg != config():
        raise ValueError("Changed input")
    write(DONE, {"config": cfg, "work": saved, "digest": digest(saved)})
    if checked() != groups:
        raise ValueError("Capture replay failed")
    print("Verified paired calculations", {k: len(v) for k, v in groups.items()})


if __name__ == "__main__":
    run()
