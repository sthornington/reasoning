"""Vary early and late operands while holding other details of a problem fixed."""

import argparse
import random
import re

import state_transfer as v
from inquiry import write
from skills_probe import Case, digest
from width_study import read

z, live = v.z, v.live
ROOT = v.ROOT / "amount"
SEED = 634837
COUNT = 16
INPUTS = ROOT / "inputs.json"
PINNED = "500f061245920d356c9a1c0f317e27549f60e47898a173009fb7609805e1c108"
CHANGES = ("base", "unit", "late", "early", "packs", "size", "cancel", "offset")
NAMES = (
    "Last by one",
    "Last by several",
    "Earlier withdrawal",
    "Pack count",
    "Pack size",
    "Withdrawals cancel",
    "Extra stock cancels",
)
ARMS = (
    "state-steps",
    "native-steps",
    "teacher",
    z.t.INTACT,
    "route-answer",
    "route-invert",
    *z.route.hybrid.FILES,
)


def family(i, rng):
    p = rng.randint(22, 48)
    n = rng.randint(11, 20)
    d = (2, 3, 5, 7)[i // 4] * (1 if i % 2 else -1)
    step = 1 if i % 4 in (0, 3) else -1
    # Vary the position of the early withdrawal. All quantities remain positive.
    costs = [rng.randint(2, 11) for _ in range(4 if i % 4 < 2 else 6)]
    j = rng.randrange(len(costs))
    costs[j] = rng.randint(max(2, 2 - d), min(11, 11 - d))
    last = rng.randint(34, 77)
    base = p * n - sum(costs) - last
    result = []
    for change in CHANGES:
        x, y = p, n
        earlier = costs.copy()
        final = last
        if change in ("packs", "offset"):
            x += step
        if change == "size":
            y += step
        if change in ("early", "cancel"):
            earlier[j] += d
        final += {"unit": 1, "late": d, "cancel": -d, "offset": step * n}.get(change, 0)
        expected = base + {
            "unit": -1,
            "late": -d,
            "early": -d,
            "packs": step * n,
            "size": step * p,
        }.get(change, 0)
        if (
            min(x, y, final, expected, *earlier) <= 0
            or x * y - sum(earlier) - final != expected
        ):
            raise ValueError("Invalid changed total")
        q = (
            f"Start with {x} packs of {y} tickets each. Remove these amounts in turn: "
            + ", ".join(map(str, earlier))
            + f". After taking out {final} more, how many remain? Give just the integer."
        )
        result.append(Case(f"{i}-{change}", change, q, str(expected)))
    return result


def panel():
    rng = random.Random(SEED)
    rows = [q for i in range(COUNT) for q in family(i, rng)]
    rng.shuffle(rows)
    if len({q.prompt for q in rows}) != len(rows):
        raise ValueError("Duplicate problem")
    return rows


def requests():
    return [(live.DIRECT, q.prompt) for q in panel()]


def verify():
    import answer_route
    import state_completion as c

    seen = {q for rows, _ in v.fit.lessons.lessons() for q, _, _ in rows}
    seen.update(x for x, _, _ in c.examples())
    seen.update(
        x for i in range(2) for pair in answer_route.candidates(i) for x, _, _ in pair
    )
    seen.update(q.prompt for q in live.fresh() + v.panel())
    if seen.intersection(q.prompt for q in panel()):
        raise ValueError("Repeated problem")


def encode():
    from transformers import AutoTokenizer

    from infer import path_for

    verify()
    tok = AutoTokenizer.from_pretrained(
        path_for("student"), fix_mistral_regex=True, local_files_only=True
    )
    live.pr.verified_inputs(tok)
    ids = live.pr.tokenize(tok, requests())["deliberating"]
    return ids, digest((requests(), ids))


def prepare():
    ids, fp = encode()
    if fp != PINNED:
        raise ValueError("Changed input tokens")
    write(INPUTS, ids)


def cache():
    rows = read(INPUTS)
    if digest((requests(), rows)) != PINNED:
        raise ValueError("Unverified questions")
    return dict(zip(requests(), rows, strict=True))


def marker(k):
    if k not in ARMS:
        raise ValueError("Unknown model")
    return ROOT / (k + ".json")


def config(k):
    return {
        **z.spec(k),
        "cases": digest(panel()),
        "inputs": PINNED,
        "layouts": None,
        "amount": 1,
    }


def score(rows):
    correct = set()
    values = {}
    targets = {}
    for q, r in zip(panel(), rows, strict=True):
        if (
            r["uid"] != q.uid
            or not 0 < r["n"] <= live.BUDGET
            or type(r["done"]) is not bool
            or (not r["done"] and r["pred"])
        ):
            raise ValueError("Invalid answer")
        text = r["pred"].strip()
        if r["done"] and q.answer == text:
            correct.add(q.uid)
        if r["done"] and re.fullmatch(r"-?[0-9]+", text):
            values[q.uid] = int(text)
        targets[q.uid] = int(q.answer)
    metrics = {}
    for key in CHANGES[1:]:
        numeric, delta, both = set(), set(), set()
        for i in range(COUNT):
            a, b = f"{i}-base", f"{i}-{key}"
            if a in correct and b in correct:
                both.add(i)
            if a in values and b in values:
                numeric.add(i)
                if values[b] - values[a] == targets[b] - targets[a]:
                    delta.add(i)
        metrics[key] = (numeric, delta, both)
    return {
        "correct": correct,
        "metrics": metrics,
        "whole": {
            i for i in range(COUNT) if all(f"{i}-{key}" in correct for key in CHANGES)
        },
    }


def checked(k):
    doc = read(marker(k))
    data = doc["data"]
    if doc["config"] != config(k) or doc["digest"] != digest(data):
        raise ValueError("Changed test")
    v.resources(k, data)
    return score(data["rows"]), data


def run(k):
    cfg = config(k)
    data = v.collect(k, cfg, panel(), cache(), marker(k).with_suffix(".log"))
    v.resources(k, data)
    stats = score(data["rows"])
    if config(k) != cfg:
        raise ValueError("Changed inputs")
    write(marker(k), {"config": cfg, "data": data, "digest": digest(data)})
    if checked(k) != (stats, data):
        raise ValueError("Rescore mismatch")
    print(
        k,
        len(stats["correct"]),
        [len(v[1]) for v in stats["metrics"].values()],
        flush=True,
    )


def jobs():
    from campaign import Work

    yield Work(
        "amount-inputs",
        INPUTS,
        ("./torch-run", "amount_response.py", "inputs"),
        (v.INPUTS,),
    )
    for k in ARMS:
        cmd = (
            ("./vllm-run", "memory_watch.py")
            if k == "teacher"
            else ("flock", ".local/gpu.lock", "python3", "-u", "memory_watch.py")
        )
        yield Work(
            "amount-" + k,
            marker(k),
            (*cmd, "amount_response.py", k),
            (INPUTS, z.route.hybrid.DONE if k in z.route.hybrid.FILES else v.marker(k)),
        )


def report():
    from followups import row

    records = {k: checked(k) for k in ARMS if marker(k).is_file()}
    if not records:
        return []
    lines = [
        "## Which arithmetic changes can the model follow unaided?",
        "",
        "We [vary an earlier withdrawal, the last withdrawal and the starting stock](ACTIVATIONS.md#does-the-one-unit-response-generalize-to-larger-changes). Each family contains a baseline and seven related questions, presented independently in shuffled order. The total stays fixed in the last two variations. The complete family requires all eight correct. Lost counts individual teacher successes missed. A dash means the teacher result or buffer measurement is unavailable. Seconds include only batched model calls.",
        "",
        "| File | Questions /128 | Families /16 | Teacher lost | GPU MiB | Seconds |",
        "|---|---:|---:|---:|---:|",
    ]
    order = [
        "teacher",
        z.t.INTACT,
        *[k for k in ARMS if k not in ("teacher", z.t.INTACT)],
    ]
    for k in order:
        if k not in records:
            continue
        result, data = records[k]
        lost = (
            len(records["teacher"][0]["correct"] - result["correct"])
            if "teacher" in records
            else "–"
        )
        mem = sum(data["buffers"].values())
        lines.append(
            row(
                z.FILES[k],
                len(result["correct"]),
                len(result["whole"]),
                lost,
                f"{mem:,.2f}" if mem else "–",
                f"{data['seconds']:.1f}",
            )
        )
    lines += [
        "",
        "The counts in each cell give the number of correct numerical changes and the number of pairs with both answers correct, each out of 16. A missing or nonnumeric answer fails both checks. A constant answer can pass a zero-change test. The seven comparisons share a baseline, so they are not independent.",
        "",
        "| File | " + " | ".join(NAMES) + " |",
        "|---|" + "---:|" * len(NAMES),
    ]
    for k in order:
        if k in records:
            metrics = records[k][0]["metrics"]
            lines.append(
                row(
                    z.FILES[k],
                    *(
                        f"{len(metrics[key][1])} / {len(metrics[key][2])}"
                        for key in CHANGES[1:]
                    ),
                )
            )
    return [*lines, ""]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arm", choices=(*ARMS, "inputs"))
    k = p.parse_args().arm
    if k == "inputs":
        prepare()
    else:
        run(k)
