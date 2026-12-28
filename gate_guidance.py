"""Cross the student's default reasoning guidance with both output protocols."""

import argparse
from collections import Counter

import gate_trial as g
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

FILES = g.t.order.PRIMARY


def marker(k, mode):
    if k not in FILES:
        raise ValueError("Unknown file")
    return g.marker(k, mode).with_name("guidance-" + mode + ".json")


def config(k, mode):
    return {
        **g.spec(k, mode),
        "guidance_version": 1,
        "supplement": digest(g.e.guidance()),
        "add": mode == "direct",
    }


async def evaluate(engine, mode):
    default = g.e.guidance() if mode == "deliberating" else ""
    if engine.mode != mode or engine.advice != default:
        raise ValueError("Unexpected prompt policy")
    engine.advice = "" if default else g.e.guidance()
    try:
        return await g.evaluate(engine, mode)
    finally:
        engine.advice = default


def checked(k, mode):
    doc = read(marker(k, mode))
    data = doc["data"]
    if (
        doc["config"] != config(k, mode)
        or doc["digest"] != digest(data)
        or not 0 < data["cost"]["seconds"] < 1e5
        or not 0 < sum(data["cost"]["buffers"].values()) < 1e6
    ):
        raise ValueError("Changed guidance condition")
    return g.score(data["rows"], mode)


def run(k, mode):
    cfg = config(k, mode)
    rows, cost = g.t.trial.adapter(
        k,
        mode,
        config=config,
        path=marker,
        evaluator=evaluate,
        files=g.t.adapter_files(k),
    )
    data = {"rows": rows, "cost": cost}
    scores = g.score(rows, mode)
    if config(k, mode) != cfg:
        raise ValueError("Study changed")
    write(marker(k, mode), {"config": cfg, "data": data, "digest": digest(data)})
    if scores != checked(k, mode):
        raise ValueError("Invalid replay")
    print(k, mode, {name: len(values) for name, values in scores.items()}, flush=True)


def jobs(k):
    from campaign import Work

    for mode in ("deliberating", "direct"):
        yield Work(
            "guidance-" + mode + "-" + k,
            marker(k, mode),
            (
                "flock",
                ".local/gpu.lock",
                ".local/research-tools/bin/python",
                "-u",
                "memory_watch.py",
                "gate_guidance.py",
                k,
                mode,
            ),
            (
                g.marker(k, "direct"),
                g.marker(k, "deliberating"),
                g.marker("teacher", mode),
            ),
        )


def first(rows):
    groups = Counter()
    for q, r in zip(g.panel(), rows, strict=True):
        if q["uid"] != r["uid"]:
            raise ValueError("Different catalog")
        if q["need"] != "read":
            groups[r["actions"][0][0]] += 1
    return [groups[name] for name in ("facts", "web", "answer")] + [
        sum(n for name, n in groups.items() if name not in ("facts", "web", "answer"))
    ]


def report():
    lines = []
    for mode, limit in g.t.MODE.items():
        if not g.marker("teacher", mode).is_file():
            continue
        teacher = g.checked("teacher", mode)[0]["minimal"]
        for k in (*g.t.order.MODELS.values(), *FILES):
            if not g.marker(k, mode).is_file():
                continue
            base = g.checked(k, mode)[0]
            for changed in (False, True):
                if changed and (k not in FILES or not marker(k, mode).is_file()):
                    continue
                data = read((marker if changed else g.marker)(k, mode))["data"]
                scores = checked(k, mode) if changed else base
                strict = scores["minimal"]
                extra = (mode == "deliberating") ^ changed
                lines.append(
                    row(
                        g.FILES[k],
                        limit,
                        "Yes" if extra else "No",
                        *first(data["rows"]),
                        len(scores["first"]),
                        len(strict),
                        len(strict & teacher),
                        len(teacher - strict),
                        len(scores["reading"]),
                        len(base["minimal"] - strict) if changed else "–",
                        len(strict - base["minimal"]) if changed else "–",
                    )
                )
    if not lines:
        return []
    return [
        "### Does the student answer before looking up the evidence?",
        "",
        "On 120 tasks that require a lookup, count the first action, including early answers. Other includes invalid and unfinished commands. Right requires the correct first source and argument. Strict requires the entire decision and supporting records with no unnecessary calls. Reading uses 24 separate controls. Teacher successes kept and missed use the same response allowance as each row.",
        "",
        "The [instruction test](ACTIVATIONS.md#which-part-of-the-deliberating-prompt-changes-search-behavior) changes only the extra system guidance within each response policy. By default the direct policy uses no supplement and the deliberating policy includes it. Lost and gained compare each modified prompt with its default at the same budget. Comparing across budgets also changes the answer prefix.",
        "",
        "| File | Tokens | Extra guidance | Card | Web | Answer | Other | Right | Strict | Kept | Missed | Reading | Lost | Gained |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("key", choices=FILES)
    parser.add_argument("mode", choices=g.t.MODE)
    args = parser.parse_args()
    run(args.key, args.mode)
