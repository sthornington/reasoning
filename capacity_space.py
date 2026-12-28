"""Continue invalid WEBYYYY-MM first actions after a single separator insertion."""

import argparse
import asyncio

import capacity_starts as s
from inquiry import write
from skills_probe import digest
from width_study import read

m, g = s.m, s.g
FILES = (s.codes.CHOSEN, s.codes.QUIET)


def marker(k):
    if k not in FILES:
        raise ValueError("No registered separator trial")
    return s.marker(k).with_name("space.json")


def repairs(cases, data):
    selected, responses = [], []
    for q, (text, n, done) in zip(cases, data, strict=True):
        fixed = s.separate(text)
        if done and text != fixed and g.e.parse(fixed, done, g.book)[0] == "web":
            if (
                g.e.parse(text, done, g.book) != ["invalid", ""]
                or fixed[:3] + fixed[4:] != text
            ):
                raise ValueError("Unexpected separator change")
            selected.append(q)
            responses.append((fixed, n, done))
    return selected, responses


def setup(k):
    s.checked(k)
    doc = read(s.marker(k))
    qs = g.panel()
    cases, responses = repairs(qs, doc["data"][: len(qs)])
    if not cases:
        raise ValueError("No requests to test")
    return (
        {
            "version": 1,
            "file": s.c.config(k, "direct")["model"],
            "evidence": digest(s.spec(k)),
            "responses": doc["digest"],
            "trial": digest((cases, responses)),
        },
        cases,
        responses,
    )


class Resume:
    def __init__(self, student, cases, responses):
        cat = read(g.h.x.h.SNAPSHOT)
        self.prompts = [g.render(q, [], cat) for q in cases]
        self.first = responses
        self.student = student

    def generate(self, inputs, budget):
        if budget != s.c.TOOLS["direct"]:
            raise ValueError("Changed budget")
        if self.first is None:
            return self.student.generate(inputs, budget)
        if self.prompts != inputs:
            raise ValueError("First turn changed")
        answers, self.first = self.first, None
        return answers


def evaluate(cases, responses, rows):
    for row, (text, n, done) in zip(rows, responses, strict=True):
        if row["actions"][0] != [*g.e.parse(text, done, g.book), n]:
            raise ValueError("Edited or mismatched first call")
    return g.score(rows, "direct", cases=cases)


def checked(k):
    cfg, cases, responses = setup(k)
    doc = read(marker(k))
    if doc["config"] != cfg or digest(doc["rows"]) != doc["digest"]:
        raise ValueError("Unverified continuation")
    return evaluate(cases, responses, doc["rows"]), cases, doc["rows"]


def run(k):
    cfg, cases, responses = setup(k)
    if m.checksum(m.path(k)) != cfg["file"]:
        raise ValueError("Wrong file")
    slots = g.e.pr.BATCH
    with (
        marker(k).with_suffix(".log").open("w") as out,
        g.e.server(
            m.path(k),
            str(m.runtime.SERVER),
            slots=slots,
            log=out,
            show_buffers=True,
            context_per_slot=g.e.pr.CONTEXT,
        ) as client,
    ):
        g.e.pr.check_template(client)
        engine = Resume(g.e.Student(client, "direct", slots), cases, responses)
        rows = asyncio.run(g.evaluate(engine, "direct", cases=cases))
        if engine.first is not None:
            raise ValueError("Missing replay")
    if cfg != setup(k)[0] or m.checksum(m.path(k)) != cfg["file"]:
        raise ValueError("Changed trial")
    score = evaluate(cases, responses, rows)
    write(marker(k), {"config": cfg, "rows": rows, "digest": digest(rows)})
    checked(k)
    print(k, len(cases), len(score["first"]), len(score["minimal"]))


def jobs():
    from campaign import Work

    for k in FILES:
        yield Work(
            k + "-space",
            marker(k),
            (
                "flock",
                ".local/gpu.lock",
                ".local/research-tools/bin/python",
                "-u",
                "memory_watch.py",
                "capacity_space.py",
                k,
            ),
            (s.marker(k), g.marker("teacher", "direct")),
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("key", choices=FILES)
    run(parser.parse_args().key)
