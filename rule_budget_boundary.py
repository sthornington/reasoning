"""Compare exact sequences and complete answers after two fixed work boundaries."""

import sys

import rule_budget_panel as panel
import rule_product_alone as a
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

t = panel.t
b = t.budget.b
ROOT = panel.ROOT / "boundaries"
ROLES = ("during", "shield", *t.budget.ARMS)
END = panel.h.live.reserve.END
LIMIT = 24
MODES = ("close", "reserved")


def marker(role):
    if role not in ROLES:
        raise ValueError("Unexpected role")
    return ROOT / (role + ".json")


def job(role):
    from campaign import Work

    return Work(
        "budget-boundary-" + role,
        marker(role),
        (*t.job(role, "fresh").command[:-3], "rule_budget_boundary.py", role),
        (a.marker(role), t.budget.STUDIES[0].DONE),
    )


def examples():
    if END != [35, 6566, 1058]:
        raise ValueError("Changed boundary")
    examples = []
    for stage, tasks in b.supplements().items():
        for skill, group in tasks.items():
            for p, y in group:
                if p[-1] != 35 or y[-1] != 2 or 2 in y[:-1] or len(y) > LIMIT:
                    raise ValueError("Broken reference")
                examples.append((stage, skill, p, y))
    if len(examples) != 64:
        raise ValueError("Unexpected example count")
    return examples


def config(role):
    marker(role)
    cfg = a.config(role)
    return {k: cfg[k] for k in ("arm", "model", "adapter", "engine", "batch")} | {
        "version": 1,
        "prompts": digest(examples()),
        "end": END,
        "limit": LIMIT,
    }


def flags(ids, target, text, gold, done):
    if (
        not ids
        or not gold
        or type(done) is not bool
        or done != (ids[-1] == 2)
        or not 0 < len(ids) <= LIMIT
        or 2 in ids[:-1]
    ):
        raise ValueError("Malformed completion")
    exact = ids == target
    correct = done and text.strip() == gold
    if exact and not correct:
        raise ValueError("Detokenization disagrees")
    return [exact, correct, done]


def checked(role, file=None):
    doc = read(file or marker(role))
    data = doc["data"]
    if (
        doc["config"] != config(role)
        or digest(data) != doc["digest"]
        or set(data) != set(MODES)
    ):
        raise ValueError("Mismatched trial")
    for values in data.values():
        if len(values) != 64:
            raise ValueError("Incomplete answers")
        for exact, correct, done in values:
            if (
                not all(type(v) is bool for v in (exact, correct, done))
                or not exact <= correct <= done
            ):
                raise ValueError("Inconsistent accuracy")
    return data


def run(role):
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config(role)
    records = examples()
    output = {}
    with a.d.ex.steps.server(
        *a.paths(role), marker(role).with_suffix(".log"), cfg
    ) as backend:
        direct = panel.h.live.pr.Portable(backend.client, backend.slots, "direct")
        goals = [
            backend.client.request("/detokenize", {"tokens": y[:-1]})["content"].strip()
            for _, _, _, y in records
        ]
        for mode in MODES:
            suffix = END[1:] if mode == "reserved" else []
            values = []
            for i in range(0, len(records), direct.slots):
                group = records[i : i + direct.slots]
                replies = direct.complete([p + suffix for _, _, p, _ in group], LIMIT)
                for j, ((_, _, _, y), reply) in enumerate(
                    zip(group, replies, strict=True)
                ):
                    text, _, done = direct.decode(reply, LIMIT)
                    values.append(flags(reply["tokens"], y, text, goals[i + j], done))
            output[mode] = values
    tmp = marker(role).with_suffix(".pending.json")
    write(tmp, {"config": cfg, "data": output, "digest": digest(output)})
    checked(role, tmp)
    tmp.replace(marker(role))
    print("Verified boundary decisions", role, flush=True)


def scores(items, values):
    rows = []
    for stage in b.STAGES:
        for skill in b.SKILLS[2:]:
            ids = [i for i, (k, v, *_) in enumerate(items) if k == stage and v == skill]
            if len(ids) != b.SIZE:
                raise ValueError("Unbalanced decisions")
            sets = []
            totals = []
            for mode in MODES:
                raw = values[mode]
                hits = {i for i in ids if raw[i][1]}
                totals.extend(
                    [
                        sum(raw[i][0] for i in ids),
                        len(hits),
                        sum(not raw[i][2] for i in ids),
                    ]
                )
                sets.append(hits)
            first, second = sets
            rows.append(
                [stage, skill, *totals, len(second - first), len(first - second)]
            )
    return rows


def report():
    ready = [role for role in ROLES if marker(role).is_file()]
    if not ready:
        return []
    items = examples()
    return [
        "### How much did the answer boundary change the score?",
        "",
        "The [boundary check](ACTIVATIONS.md#does-the-answer-boundary-hide-correct-use-of-supplied-work) replays eight questions per row with the same supplied work in the deployment engine. Close ends only the work field. Reserved appends the two additional controller tokens. Exact requires every target token through stop. Text requires a finished reply equal to the target after stripping outer whitespace. Unfinished means no stop. Gains and losses compare text successes. The diagnostic gives prior work that can contain the answer.",
        "",
        "| File | Sample | Skill | Close exact | Text | Unfinished | Reserved exact | Text | Unfinished | Gained | Lost |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *(
            row(role, *values)
            for role in ready
            for values in scores(items, checked(role))
        ),
        "",
    ]


if __name__ == "__main__":
    run(sys.argv[1])
