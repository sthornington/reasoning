"""Require complete unassisted output for every corner of the matched comparison."""

import argparse

import capacity_starts as s
import evidence_weight as w
from inquiry import write
from skills_probe import digest
from width_study import read

m, e = w.m, w.e
ALL = (*w.FREE, *m.GAIN)


def marker(k):
    if k not in ALL:
        raise ValueError("Unknown record edit")
    return s.marker(k).with_name("evidence-cross.json")


def config(k):
    marker(k)
    if digest(e.examples()) != e.PROMPTS:
        raise ValueError("Changed training or check prompts")
    return {
        "version": 1,
        "prompts": e.PROMPTS,
        "file": s.c.config(k, "direct")["model"],
        "runtime": m.runtime.checked(),
        "budget": s.c.TOOLS["direct"],
        "batch": s.g.e.pr.BATCH,
    }


def count(group, responses):
    if len(group) != e.COUNT:
        raise ValueError("Incomplete evaluation")
    hits = []
    for sample, (text, n, done) in zip(group, responses, strict=True):
        if (
            not isinstance(text, str)
            or type(n) is not int
            or not 1 <= n <= 24
            or type(done) is not bool
            or not done
            and (text or n != 24)
        ):
            raise ValueError("Invalid stop or response")
        hits.append(done and text.strip() == sample["gold"])
    crossed = hits[: e.QUADS * 4]
    return {
        "match": sum(v for i, v in enumerate(crossed) if i % 4 in (0, 3)),
        "miss": sum(v for i, v in enumerate(crossed) if i % 4 in (1, 2)),
        "four": sum(all(crossed[i : i + 4]) for i in range(0, len(crossed), 4)),
        "eight": sum(all(crossed[i : i + 8]) for i in range(0, len(crossed), 8)),
        "others": [sum(hits[j : j + 12]) for j in range(48, 96, 12)],
    }


def score(rows):
    if len(rows) != 2 * e.COUNT:
        raise ValueError("Missing responses")
    return [
        count(group, rows[j : j + e.COUNT])
        for j, group in zip((0, e.COUNT), e.examples(), strict=True)
    ]


def checked(k):
    doc = read(marker(k))
    if doc["config"] != config(k) or digest(doc["rows"]) != doc["digest"]:
        raise ValueError("Changed free generations")
    return score(doc["rows"])


def run(k):
    cfg = config(k)
    if m.checksum(m.path(k)) != cfg["file"]:
        raise ValueError("Wrong deployment")
    prompts = [(q["system"], q["user"]) for group in e.examples() for q in group]
    data = [list(v) for v in s.generate(k, marker(k), prompts, cfg)]
    score(data)
    if cfg != config(k) or m.checksum(m.path(k)) != cfg["file"]:
        raise ValueError("Changed experiment")
    write(marker(k), {"config": cfg, "digest": digest(data), "rows": data})
    print(k, checked(k))


def jobs():
    from campaign import Work

    for k in ALL:
        yield Work(
            k + "-matched-actions",
            marker(k),
            (
                "flock",
                ".local/gpu.lock",
                ".local/research-tools/bin/python",
                "-u",
                "memory_watch.py",
                "evidence_match_live.py",
                k,
            ),
            (s.c.marker(k, "direct"), e.MAP),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("key", choices=ALL)
    run(p.parse_args().key)
