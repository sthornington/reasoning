"""Resolve invalid first actions on real files, keeping responses off the site."""

import argparse
import re

import capacity_codes as codes
import capacity_live as c
from inquiry import write
from skills_probe import digest
from width_study import read

m, g, lessons = c.m, c.g, codes.lessons
OLD = (codes.BASE, *m.LEVELS)


def marker(k):
    return c.marker(k, "direct").with_name("first-actions.json")


def items():
    cat = read(g.h.x.h.SNAPSHOT)
    prompts = [g.render(q, [], cat) for q in g.panel()]
    rows = lessons.examples()
    if digest(rows) != lessons.LESSONS:
        raise ValueError("Wrong calibration")
    prompts.extend((r["system"], r["user"]) for group in rows for r in group)
    if len(prompts) != 144 + 2 * lessons.COUNT or len(set(prompts)) != len(prompts):
        raise ValueError("Repeated or missing prompt")
    return prompts


def spec(k):
    return {
        "version": 1,
        "inputs": digest(items()),
        "budget": c.TOOLS["direct"],
        "run": digest(c.config(k, "direct")),
        "batch": g.e.pr.BATCH,
        "original": read(c.marker(k, "direct"))["digest"],
    }


def evaluate(k, cfg, data):
    if len(data) != len(items()) or any(
        not isinstance(text, str)
        or type(n) is not int
        or not 1 <= n <= cfg["budget"]
        or type(done) is not bool
        or not done
        and (text or n != cfg["budget"])
        for text, n, done in data
    ):
        raise ValueError("Incomplete replay")
    _, doc = c.checked(k, "direct")
    replay = []
    for q, original, (text, n, done) in zip(
        g.panel(), doc["second"]["rows"], data[:144], strict=True
    ):
        kind, key = g.e.parse(text, done, g.book)
        event = [kind, key, n]
        replay.append(
            (q["condition"], classify(q, text, done), event == original["actions"][0])
        )
    exact = []
    for group, responses in zip(
        lessons.examples(), (data[144:204], data[204:]), strict=True
    ):
        exact.append(
            [
                done and text.strip() == row["gold"]
                for row, (text, _, done) in zip(group, responses, strict=True)
            ]
        )
    return replay, exact


def separate(text):
    """Insert just one separator. Never guess a missing month or alter a digit."""
    return re.sub(r"\AWEB([0-9]{4}-[0-9]{2})\Z", r"WEB \1", text)


def classify(q, text, done):
    if not done:
        return "limit"
    kind, key = g.e.parse(text, done, g.book)
    if kind == "invalid":
        if separate(text) != text:
            return "joined right" if text[3:] == q["month"] else "joined other"
        parts = text.split()
        if not parts:
            return "empty"
        return g.e.task.malformed_reason(text)
    if kind == "answer":
        return "verdict"
    return kind + (" right" if key == g.e.keys(q)[kind] else " other")


def checked(k):
    d = read(marker(k))
    # Student.generate returns triples as tuples. JSON stores those as arrays.
    records = [tuple(v) for v in d["data"]]
    if d["config"] != spec(k) or digest(records) != d["digest"]:
        raise ValueError("Changed action replay")
    return evaluate(k, d["config"], records)


def generate(k, target, prompts, cfg):
    with (
        target.with_suffix(".log").open("w") as out,
        g.e.server(
            m.path(k),
            str(m.runtime.SERVER),
            slots=cfg["batch"],
            log=out,
            show_buffers=True,
            context_per_slot=g.e.pr.CONTEXT,
        ) as client,
    ):
        g.e.pr.check_template(client)
        student = g.e.Student(client, "direct", cfg["batch"])
        return student.generate(prompts, cfg["budget"])


def run(k):
    cfg = spec(k)
    expected = c.config(k, "direct")["model"]
    if m.checksum(m.path(k)) != expected:
        raise ValueError("Wrong file")
    data = generate(k, marker(k), items(), cfg)
    if cfg != spec(k) or m.checksum(m.path(k)) != expected:
        raise ValueError("Changed trial")
    evaluate(k, cfg, data)
    write(marker(k), {"config": cfg, "data": data, "digest": digest(data)})
    replay, exact = checked(k)
    print(k, "identical", sum(a[-1] for a in replay), "exact", [sum(v) for v in exact])


def jobs(keys=OLD):
    from campaign import Work

    for k in keys:
        yield Work(
            f"{k}-first-actions",
            marker(k),
            (
                "flock",
                ".local/gpu.lock",
                ".local/research-tools/bin/python",
                "-u",
                "memory_watch.py",
                "capacity_starts.py",
                k,
            ),
            (c.marker(k, "direct"), codes.DONE),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("key", choices=m.ALL)
    run(parser.parse_args().key)
