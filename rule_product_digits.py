"""Run each standalone physical copy on supplied expression prefixes."""

import sys

import rule_balance_path as calc
import rule_budget_files as budget
import rule_card_contrast as contrast
import rule_card_port as port
import rule_card_pull as pull
import rule_card_sites as sites
import rule_choice_files as choice
import rule_compact as compact
import rule_compact_math as compact_math
import rule_group_files as groups
import rule_group_gate as gates
import rule_group_slope as slope
import rule_handoff_files as handoff
import rule_local_repair as local
import rule_margin_trade as tradeoff
import rule_math_guard as math_guard
import rule_pair_distill as paired
import rule_pair_spaces as spaces
import rule_product_files as f
import rule_product_trade as trade
import rule_tool_center as center
import rule_width_files as mix
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

q = f.q
ex = q.ex
ROLES = (*ex.ROLES, *f.ARMS)
LIMIT = 8


def marker(name):
    if name not in (*ROLES, *trade.ARMS):
        raise ValueError("Unknown product probe")
    return study(name).ROOT / ("complete-" + name + ".json")


def study(name):
    for experiment in (
        *budget.STUDIES,
        local,
        handoff,
        mix,
        center,
        contrast,
        *port.STUDIES,
        *groups.STUDIES,
        *gates.STUDIES,
        pull,
        sites,
        slope,
        calc,
        tradeoff,
        paired,
        spaces,
        math_guard,
        compact,
        compact_math,
    ):
        if name in experiment.ARMS:
            return experiment
    if name in choice.ARMS:
        return choice
    return trade if name in trade.ARMS else f


def jobs(roles=ROLES):
    import rule_anchor_trial as t
    from campaign import Work

    for name in roles:
        yield Work(
            "rule-product-digits-" + name,
            marker(name),
            (*t.job(name, "direct").command[:-3], "rule_product_digits.py", name),
            (study(name).DONE,),
        )


def config(name):
    files = study(name).records()["files"]
    if name in ex.ROLES:
        plan = ex.config(name, "draft")
    else:
        rec = files[name]
        plan = {"model": rec["model"], "adapter": rec["sha256"]}
    return {
        "version": 1,
        "name": name,
        "model": plan["model"],
        "adapter": plan["adapter"],
        "engine": checksum(ex.steps.m.layer_trial.runtime.SERVER),
        "inputs": f.TOKEN_PIN,
        "batch": ex.live.BATCH,
        "limit": LIMIT,
    }


def answers(split):
    pairs = q.examples()[: q.N] if split == "discovery" else q.examples()[q.N :]
    return [ex.steps.tokens(str(x * (y + j))[1:]) for x, y in pairs for j in (0, 1)]


def flags(tokens, target):
    if not 1 <= len(tokens) <= LIMIT or 2 in tokens[:-1] or len(target) != 2:
        raise ValueError("Bad token count")
    return [
        tokens[0] == target[0],
        len(tokens) > 2 and tokens[:2] == target and not 1048 <= tokens[2] <= 1057,
    ]


def checked(name, file=None):
    doc = read(file or marker(name))
    data = doc["data"]
    if (
        set(data) != set(q.SPLITS)
        or doc["config"] != config(name)
        or doc["digest"] != digest(data)
    ):
        raise ValueError("Changed digit replay")
    results = {}
    for k, rows in data.items():
        if len(rows) != 2 * q.N or any(
            type(a) is not bool or type(b) is not bool or b > a for a, b in rows
        ):
            raise ValueError("Bad product counts")
        correct = [b for a, b in rows]
        results[k] = [
            sum(a for a, b in rows),
            sum(correct),
            sum(x and y for x, y in zip(correct[::2], correct[1::2], strict=True)),
        ]
    return results


def restore_inputs(data):
    # JSON stores the (prompt, label) tuples produced by q.inputs as arrays.
    raw = {k: [tuple(pair) for pair in rows] for k, rows in data.items()}
    if digest(raw) != f.TOKEN_PIN:
        raise ValueError("Changed prompts")
    return raw


def run(name):
    cfg = config(name)
    raw = restore_inputs(read(f.INPUTS))
    file = marker(name)
    parent = study(name)
    paths = (
        ex.files(name) if name in ex.ROLES else (parent.model(name), parent.path(name))
    )
    data = {}
    n = ex.live.BATCH
    with ex.steps.server(*paths, file.with_suffix(".log"), cfg) as engine:
        for k in q.SPLITS:
            targets = answers(k)
            rows = []
            for i in range(0, len(targets), n):
                group = raw[k][i : i + n]
                result = engine.complete(
                    [v[0] for v in group], LIMIT, cache_prompt=False
                )
                for (_, label), r, expected in zip(
                    group, result, targets[i : i + n], strict=True
                ):
                    if label != expected[:1]:
                        raise ValueError("Changed digit target")
                    engine.decode(r, LIMIT)
                    rows.append(flags(r["tokens"], expected))
            data[k] = rows
    tmp = file.with_suffix(".pending.json")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    print("Verified deployed products", name, checked(name, tmp), flush=True)
    tmp.replace(file)


if __name__ == "__main__":
    run(sys.argv[1])
