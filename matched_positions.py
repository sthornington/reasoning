"""Compare two ways to make an identical correction on the same maps."""

import argparse
import random
import re
from functools import cache

import moving_revision as moving
import route_revision as v
from inquiry import write
from skills_probe import digest

SPLIT = "equivalent_changes"
BASE = v.r.ROOT / SPLIT
INPUTS = BASE / "inputs.json"
SEED = 193781
N = 32
KEYS = (v.trained.PARENT, *v.trained.KEYS)


def table(s):
    return dict(re.findall(r"([A-Z]) -> ([A-Z])", s))


def equivalent(before, after):
    """Solve T6' T5 = T6 T5' independently of the start or stop request."""
    lines = before.splitlines()
    fifth = table(lines[4])
    edited = table(after.splitlines()[4])
    sixth = table(lines[5])
    inverse = {v: k for k, v in fifth.items()}
    lines[5] = (
        "Step 6: "
        + ", ".join(f"{k} -> {sixth[edited[inverse[k]]]}" for k in sixth)
        + "."
    )
    return "\n".join(lines)


@cache
def cases():
    return make_cases(SEED, N, "matched")


def make_cases(seed, count, tag):
    rng = random.Random(seed)
    rows = []
    for i in range(count):
        family = list(v.family(f"{tag}-{i}", rng, (2, 5, 6)))
        other = equivalent(family[0].prefix, family[1].prefix)
        for orig, edit in zip(family[::2], family[1::2], strict=True):
            rows.extend(
                (
                    orig,
                    edit,
                    edit._replace(
                        prefix=other,
                        prompt=edit.prompt.replace(edit.prefix, other),
                        uid=edit.uid + "-last",
                    ),
                )
            )
    old = {
        q.prefix
        for split in (
            "depth_fit",
            "depth_projection",
            "depth_final",
            v.SPLIT,
            moving.SPLIT,
        )
        for q in v.r.panel(split)
    }
    if (
        len(rows) != count * 18
        or len({q.prompt for q in rows}) != len(rows)
        or len({q.uid for q in rows}) != len(rows)
        or old.intersection(q.prefix for q in rows)
    ):
        raise ValueError("Missing or repeated map")
    for q in rows:
        start, stop = re.search(
            r"Begin on ([A-Z])\. Where are you immediately after step (\d)", q.prompt
        ).groups()
        answer = start
        for line in q.prefix.splitlines()[: int(stop)]:
            answer = table(line)[answer]
        if q.gold != answer:
            raise ValueError("Changed solution")
    return tuple(rows)


def prompts():
    return [(v.r.DIRECT, q.prompt) for q in cases()]


def tokenize():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        v.LAB / v.trained.SOURCE / "model",
        fix_mistral_regex=True,
        local_files_only=True,
    )
    v.pr.verified_inputs(tok)
    ids = v.pr.tokenize(tok, prompts())["direct"]
    write(INPUTS, {"data": ids, "digest": digest((prompts(), ids))})
    print(v.r.protocol(SPLIT), digest((prompts(), ids)))


def tokens():
    data = v.read(INPUTS)
    if (
        v.r.protocol(SPLIT)
        != "553ad5ec829f686d33cd60c9545c950ca425d630e3cf208f626d8c1aee2907a8"
        or data["digest"]
        != "60798dcc24960267fe8ff8aec5f6fe04bc06bf2f962865469f1faa45249d00d9"
        or digest((prompts(), data["data"])) != data["digest"]
    ):
        raise ValueError("Changed inputs")
    return data


def marker(k):
    return BASE / (k + "-direct.json")


def record(k, fp, rows):
    return {
        "key": k,
        "model": fp,
        "answers": digest(rows),
        "panel": v.r.protocol(SPLIT),
        "tokens": tokens()["digest"],
    }


def checked(k):
    fp = v.fingerprint(k)
    rows = v.r.check(v.read(v.r.path(k, SPLIT, "direct")), fp, SPLIT, "direct")
    if v.read(marker(k)) != record(k, fp, rows):
        raise ValueError("Changed matched comparison")
    return rows


def score(rows):
    hits = [
        a["done"] and a["answer"] == q.gold for a, q in zip(rows, cases(), strict=True)
    ]
    five, six = (
        {
            i // 6
            for i in range(0, len(hits), 6)
            if all(hits[i + j] for j in (0, 3, delta, delta + 3))
        }
        for delta in (1, 2)
    )
    return sum(hits), five, six


def jobs():
    from campaign import Work

    yield Work(
        "matched-positions-inputs",
        INPUTS,
        ("./torch-run", "matched_positions.py", "inputs"),
        (v.pr.TOKENS,),
    )
    for k in (*KEYS, "teacher"):
        cmd = (
            ("./vllm-run", "memory_watch.py")
            if k == "teacher"
            else (
                "flock",
                ".local/gpu.lock",
                ".local/research-tools/bin/python",
                "-u",
                "memory_watch.py",
            )
        )
        yield Work(
            "matched-positions-" + k,
            marker(k),
            (*cmd, "matched_positions.py", k),
            (v.TEACHER if k == "teacher" else moving.marker(k), INPUTS),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key", choices=("teacher", "inputs", *KEYS))
    k = p.parse_args().key
    if k == "inputs":
        tokenize()
        tokens()
    else:
        if k == "teacher":
            from teach_large import LargeTeacher

            tokens()
            fp = v.fingerprint(k)
            engine = LargeTeacher(context=1536, memory_fraction=0.695)
            engine.thinking = False
            rows = v.r.collect(engine, k, fp, SPLIT, "direct")
        else:
            fp, rows = v.run_student(
                k, "direct", tokens()["data"], prompts(), BASE, SPLIT
            )
        write(marker(k), record(k, fp, rows))
        checked(k)
        # Reuse the resident teacher for the matched long-deadline panel.
        if (
            k == "teacher"
            and moving.LONG.is_file()
            and not moving.marker(k, moving.MODE).exists()
        ):
            moving.teacher(engine, moving.MODE)
