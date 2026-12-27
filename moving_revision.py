"""New map families with a varying location for the changed table."""

import random
from functools import cache

import route_revision as v
from inquiry import write
from skills_probe import digest

SPLIT = "moving_change"
BASE = v.r.ROOT / SPLIT
INPUTS = BASE / "inputs.json"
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
    ids = v.pr.tokenize(tok, prompts())["direct"]
    write(INPUTS, {"data": ids, "digest": digest((prompts(), ids))})
    print(v.r.protocol(SPLIT), digest((prompts(), ids)))


def marker(k):
    return BASE / (k + "-direct.json")


def tokens():
    info = v.read(INPUTS)
    if (
        info["digest"]
        != "8881b1631044a3d208c48b1cd1d5807705d063c9a6398a290b40249541723536"
        or digest((prompts(), info["data"])) != info["digest"]
        or v.r.protocol(SPLIT)
        != "f4fbb0f7b190eceb5f360c932445682b8d0da87954bd9b2bb42a55c1d61ca1fd"
    ):
        raise ValueError("Changed moving-map protocol")
    return info


def record(k, fp, rows):
    return {
        "key": k,
        "fp": fp,
        "protocol": v.r.protocol(SPLIT),
        "inputs": tokens()["digest"],
        "answers": digest(rows),
    }


def checked(k):
    fp = v.fingerprint(k)
    rows = v.r.check(v.read(v.r.path(k, SPLIT, "direct")), fp, SPLIT, "direct")
    if v.read(marker(k)) != record(k, fp, rows):
        raise ValueError("Changed moving-map outputs")
    return rows


def teacher(engine):
    fp = v.fingerprint("teacher")
    engine.thinking = False
    rows = v.r.collect(engine, "teacher", fp, SPLIT, "direct")
    write(marker("teacher"), record("teacher", fp, rows))
    checked("teacher")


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


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key", choices=("inputs", *KEYS))
    k = p.parse_args().key
    if k == "inputs":
        tokenize()
        tokens()
    else:
        fp, rows = v.run_student(k, "direct", tokens()["data"], prompts(), BASE, SPLIT)
        write(marker(k), record(k, fp, rows))
        checked(k)
