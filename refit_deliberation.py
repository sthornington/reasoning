"""Replay an evenly spaced subset with a reasoning budget and a matched 120B run."""

import argparse
from functools import lru_cache

import refit_transfer as t
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

BUDGET = 768
POSITIONS = tuple(i for i in range(128) if i % 8 < 2)


@lru_cache(maxsize=1)
def panels():
    return [[p[i] for i in POSITIONS] for p in t.panels()]


def marker(role):
    return t.marker(role).with_name("projection-deliberation.json")


def spec(role):
    cfg = t.spec(role)
    return {
        **cfg,
        "budget": BUDGET,
        "panels": digest(panels()),
        "positions": list(POSITIONS),
        "short": digest(read(t.marker(role))),
    }


def verify(role, doc):
    data = doc["data"]
    direct = t.checked(role)
    if (
        doc["config"] != spec(role)
        or doc["digest"] != digest(data)
        or set(data) != set(direct)
    ):
        raise ValueError("Invalid long comparison")
    for arm, item in data.items():
        for sample, cases in zip(item["answers"], panels(), strict=True):
            t.outcome(sample, cases, BUDGET)
        if role != "teacher" and (
            item["peak"] <= 0
            or any(item[k] != direct[arm][k] for k in ("parameters", "errors"))
        ):
            raise ValueError("Refit did not reproduce the short-budget states")
    return data


def checked(role):
    return verify(role, read(marker(role)))


def run(role):
    cfg = spec(role)
    if role == "teacher":
        from teach_large import LargeTeacher

        engine = LargeTeacher(context=1536, memory_fraction=0.695)
        engine.thinking = True
        data = {
            "teacher": {"answers": [t.generate(engine, c, BUDGET) for c in panels()]}
        }
    else:
        import torch

        torch.set_num_threads(2)
        engine = t.tr.Student(thinking=True, role=role, direct=True)
        engine.model.requires_grad_(False)
        with torch.no_grad():
            data = t.trial(role, engine, cfg, questions=panels(), budget=BUDGET)
    doc = {"config": cfg, "data": data, "digest": digest(data)}
    verify(role, doc)
    write(marker(role), doc)
    checked(role)


def jobs():
    from campaign import Work

    for role in t.LABELS:
        cmd = (
            ("./vllm-run", "memory_watch.py") if role == "teacher" else ("./torch-run",)
        )
        deps = [t.marker(role)]
        if role != "teacher":
            deps.append(marker("teacher"))
        yield Work(
            "refit-deliberation-" + role,
            marker(role),
            (*cmd, "refit_deliberation.py", role),
            tuple(deps),
        )


def report():
    if not marker("teacher").exists():
        return []
    from refit_transfer_report import transfers

    rows = []
    for role in t.LABELS:
        if not marker(role).exists():
            continue
        data = checked(role)
        short = t.checked(role)
        for i, cases in enumerate(panels()):
            groups = {
                k: t.outcome(v["answers"][i], cases, BUDGET) for k, v in data.items()
            }
            ref = t.outcome(checked("teacher")["teacher"]["answers"][i], cases, BUDGET)[
                1
            ]
            for key, (hits, pairs) in groups.items():
                sample = data[key]["answers"][i]
                direct = t.outcome(short[key]["answers"][i], t.panels()[i])[1]
                prior = {
                    j for j in range(len(cases) // 2) if POSITIONS[2 * j] // 2 in direct
                }
                comparison = groups.get("cut", (None, pairs))[1]
                stats = (
                    transfers(ref, comparison, pairs)
                    if role != "teacher"
                    else ["–"] * 4
                )
                rows.append(
                    row(
                        t.LABELS[role],
                        i + 1,
                        t.ARMS.get(key, "Reference"),
                        len(prior),
                        len(hits),
                        len(pairs),
                        len(pairs - prior),
                        len(prior - pairs),
                        sum(not v[3] for v in sample["rows"]),
                        *stats,
                        f"{sample['seconds']:.1f}",
                    )
                )
    return [
        "### What changes with a longer reasoning budget?",
        "",
        "This [follow-up](ACTIVATIONS.md#what-changes-with-a-longer-reasoning-budget) uses the first pair of every four on each new panel. Direct and long scores require complete pairs on exactly the same 16 problems. Gained and lost compare 768-token deliberation with 24-token direct answers. Cutoffs count individual unfinished answers. Teacher columns track the long-budget 120B successes. Their gains and losses compare each arm with its own unmodified cut at 768 tokens. Times cover generation on the entire set.",
        "",
        "| Model | Set | Fit | Direct /16 | Long singles /32 | Long /16 | Gained | Lost | Cutoffs | Teacher kept | Missed | Gained vs cut | Lost vs cut | Seconds |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("role", choices=t.LABELS)
    run(cli.parse_args().role)
