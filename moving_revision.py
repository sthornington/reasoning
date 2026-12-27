"""New map families with a varying location for the changed table."""

import random
from functools import cache

import route_revision as v
from inquiry import write
from skills_probe import digest

SPLIT = "moving_change"
BASE = v.r.ROOT / SPLIT
INPUTS = BASE / "inputs.json"
LONG = BASE / "thinking.json"
MODE = "deliberating"
LIMITS = ((1, 2, 5), (2, 3, 4), (2, 4, 6), (3, 5, 6), (4, 5, 5), (2, 6, 6))
SEED = 7213395
KEYS = ("parent-core", "selective-narrow-full", v.trained.PARENT, *v.trained.KEYS)


@cache
def cases():
    rng = random.Random(SEED)
    qs = tuple(
        q
        for i, limits in enumerate(LIMITS * 4)
        for q in v.family("vary-" + str(i), rng, limits)
    )
    old = {
        q.prefix
        for part in ("depth_fit", "depth_projection", "depth_final", v.SPLIT)
        for q in v.r.panel(part)
    }
    if (
        len(qs) != 288
        or len({q.prompt for q in qs}) != len(qs)
        or any(q.prefix in old for q in qs)
    ):
        raise ValueError("Repeated questions")
    for i in range(0, len(qs), 4):
        a, b, c, d = qs[i : i + 4]
        if (
            a.gold != b.gold
            or c.gold == d.gold
            or a.prefix != c.prefix
            or b.prefix != d.prefix
        ):
            raise ValueError("Broken counterfactual")
    return qs


def prompts():
    return [(v.r.DIRECT, q.prompt) for q in cases()]


def tokenize():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        v.LAB / v.STUDENTS["parent-core"] / "model",
        fix_mistral_regex=True,
        local_files_only=True,
    )
    v.pr.verified_inputs(tok)
    prepared = v.pr.tokenize(tok, prompts())
    write(LONG, {"data": prepared[MODE], "digest": digest((prompts(), prepared[MODE]))})
    ids = prepared["direct"]
    write(INPUTS, {"data": ids, "digest": digest((prompts(), ids))})
    print(v.r.protocol(SPLIT), digest((prompts(), ids)))


def marker(k, mode="direct"):
    return BASE / (k + "-" + mode + ".json")


def tokens(mode="direct"):
    file, expected = {
        "direct": (
            INPUTS,
            "8881b1631044a3d208c48b1cd1d5807705d063c9a6398a290b40249541723536",
        ),
        MODE: (
            LONG,
            "d31aee47ce6d185c841b63904756cd7287675e8230af1785290f2de1165a3f48",
        ),
    }[mode]
    info = v.read(file)
    if (
        info["digest"] != expected
        or digest((prompts(), info["data"])) != info["digest"]
        or v.r.protocol(SPLIT)
        != "f4fbb0f7b190eceb5f360c932445682b8d0da87954bd9b2bb42a55c1d61ca1fd"
    ):
        raise ValueError("Changed moving-map protocol")
    return info


def record(k, fp, rows, mode="direct"):
    return {
        "key": k,
        "fp": fp,
        "protocol": v.r.protocol(SPLIT),
        "inputs": tokens(mode)["digest"],
        "answers": digest(rows),
    }


def checked(k, mode="direct"):
    fp = v.fingerprint(k)
    rows = v.r.check(v.read(v.r.path(k, SPLIT, mode)), fp, SPLIT, mode)
    if v.read(marker(k, mode)) != record(k, fp, rows, mode):
        raise ValueError("Changed moving-map outputs")
    return rows


def teacher(engine, mode="direct"):
    tokens(mode)
    fp = v.fingerprint("teacher")
    engine.thinking = mode == MODE
    rows = v.r.collect(engine, "teacher", fp, SPLIT, mode)
    write(marker("teacher", mode), record("teacher", fp, rows, mode))
    checked("teacher", mode)


def jobs():
    from campaign import Work

    yield Work(
        "moving-inputs",
        INPUTS,
        ("./torch-run", "moving_revision.py", "inputs"),
        (v.pr.TOKENS,),
    )
    for k in KEYS:
        yield Work(
            "moving-" + k,
            marker(k),
            (
                "flock",
                ".local/gpu.lock",
                ".local/research-tools/bin/python",
                "-u",
                "memory_watch.py",
                "moving_revision.py",
                k,
            ),
            (v.marker(k, "direct"), INPUTS),
        )


def long_jobs():
    from campaign import Work

    yield Work(
        "moving-long-inputs",
        LONG,
        ("./torch-run", "moving_revision.py", "inputs"),
        (INPUTS,),
    )
    yield Work(
        "moving-long-teacher",
        marker("teacher", MODE),
        ("./vllm-run", "memory_watch.py", "moving_revision.py", "teacher", MODE),
        (LONG, v.TEACHER),
    )
    for k in KEYS:
        yield Work(
            "moving-long-" + k,
            marker(k, MODE),
            (
                "flock",
                ".local/gpu.lock",
                ".local/research-tools/bin/python",
                "-u",
                "memory_watch.py",
                "moving_revision.py",
                k,
                MODE,
            ),
            (marker("teacher", MODE), marker(k), LONG),
        )


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key", choices=("inputs", "teacher", *KEYS))
    p.add_argument("mode", nargs="?", choices=v.r.MODES, default="direct")
    args = p.parse_args()
    k, mode = args.key, args.mode
    if k == "inputs":
        tokenize()
        tokens()
        tokens(MODE)
    elif k == "teacher":
        from teach_large import LargeTeacher

        teacher(LargeTeacher(context=1536, memory_fraction=0.695), mode)
    else:
        fp, rows = v.run_student(k, mode, tokens(mode)["data"], prompts(), BASE, SPLIT)
        write(marker(k, mode), record(k, fp, rows, mode))
        checked(k, mode)
