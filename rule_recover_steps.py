"""Find the first broken calculation in deployed repairs without exposing test work."""

import re
import sys
from contextlib import contextmanager

import rule_recover_trial as trial
from binding_portable import checksum
from digit_stage import tokens
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

fit, m, live = trial.fit, trial.m, trial.c.live
BASE = "sequence4"
ROOT = m.folder(BASE) / "steps"
ARMS = (*m.METHODS, "open-spread")
STAGES = ("free", "multiply", "withdraw", "finish", "changed")
LIMIT = 128


def marker(name):
    if name not in ARMS:
        raise ValueError("Unknown arithmetic repair")
    return ROOT / (name + ".json")


def jobs():
    from campaign import Work

    for name in ARMS:
        yield Work(
            "rule-recover-steps-" + name,
            marker(name),
            (*trial.t.job(BASE, "fresh").command[:-3], "rule_recover_steps.py", name),
            (trial.marker(BASE, name, "fresh"),),
        )


def calculation(text, answer, index):
    n, size, *earlier, final = map(int, re.findall(r"\d+", text))
    product = n * size
    prior = product - sum(earlier)
    if not earlier or str(prior - final) != answer:
        raise ValueError("Inconsistent arithmetic")
    # Use the same shift for both members. Keep the supplied number width fixed.
    sign = (-1) ** (index // 2)
    delta = next(
        d
        for d in (3 * sign, -3 * sign)
        if len(str(prior + d)) == len(str(prior)) and prior + d > 0
    )
    expr = f"{n}*{size}="
    past = expr + f"{product}. {product}-" + "-".join(map(str, earlier)) + "="

    def last(x):
        return past + f"{x}. {x}-{final}"

    return (
        {
            "free": "",
            "multiply": expr,
            "withdraw": past,
            "finish": last(prior),
            "changed": last(prior + delta),
        },
        answer,
        str(int(answer) + delta),
        product,
        prior,
    )


def panel():
    fresh = trial.c.fresh
    bank = fresh.validate(read(fresh.INPUTS))
    qs = [q for q in fresh.panel()[0] if q.domain == "balance"]
    data = []
    for i, q in enumerate(qs):
        prefix = bank[(live.DIRECT, q.prompt)]
        steps = calculation(q.prompt, q.answer, i)
        if prefix[-1] != 34 or any(
            len(prefix) + len(t) + LIMIT >= live.pr.CONTEXT for t in steps[0].values()
        ):
            raise ValueError("Invalid work field")
        data.append((q.uid, prefix, *steps))
    if len(data) != 16:
        raise ValueError("Incomplete arithmetic set")
    for a, b in zip(data[::2], data[1::2], strict=True):
        if a[2]["withdraw"] != b[2]["withdraw"] or any(
            int(a[j]) != int(b[j]) + 1 for j in (3, 4)
        ):
            raise ValueError("Unmatched withdrawals")
    return data


def config(name):
    marker(name)
    trial.checked(BASE, name, "fresh")
    cfg = read(trial.marker(BASE, name, "fresh"))["plan"]
    return {
        "version": 1,
        "model": cfg["model"],
        "adapter": cfg["adapter"],
        "engine": checksum(m.layer_trial.runtime.SERVER),
        "tasks": digest(panel()),
        "limit": LIMIT,
        "stages": list(STAGES),
    }


@contextmanager
def server(model, adapter, log, cfg):
    def check():
        if (
            checksum(model) != cfg["model"]
            or (checksum(adapter) if adapter else None) != cfg["adapter"]
            or checksum(m.layer_trial.runtime.SERVER) != cfg["engine"]
        ):
            raise ValueError("Changed experiment files")

    check()
    log.parent.mkdir(exist_ok=True, parents=True)
    with (
        log.open("w") as stream,
        live.server(
            model,
            str(m.layer_trial.runtime.SERVER),
            slots=live.BATCH,
            log=stream,
            show_buffers=True,
            context_per_slot=live.pr.CONTEXT,
            adapter=adapter,
        ) as client,
    ):
        if adapter:
            live.verify_adapter(client, adapter)
        live.pr.check_template(client)
        yield live.pr.Portable(client, live.BATCH, "deliberating")
        if adapter:
            live.verify_adapter(client, adapter)
    check()


def observe(case, stage, text, ids):
    """Only store scored fields. No private calculations persisted for test cases."""
    uid, _, steps, _, _, product, prior = case
    if not ids or len(ids) > LIMIT or (ids[-1] != 2 and (text or len(ids) != LIMIT)):
        raise ValueError("Invalid response")
    work = tokens(steps[stage]) + ids[: ids.index(35) if 35 in ids else len(ids)]

    def begins(s):
        return work[: len(s)] == tokens(s)

    a = steps["multiply"]
    b = steps["withdraw"]
    return [
        uid,
        text,
        len(ids),
        ids[-1] == 2 and 35 in ids,
        begins(a),
        begins(a + str(product) + "."),
        begins(b),
        begins(b + str(prior) + "."),
        begins(steps["finish"]),
    ]


def score(data, cases):
    if set(data) != set(STAGES):
        raise ValueError("Missing stage")
    scores = {}
    for stage in STAGES:
        rows = data[stage]
        for rec, c in zip(rows, cases, strict=True):
            if (
                len(rec) != 9
                or rec[0] != c[0]
                or not isinstance(rec[1], str)
                or not 1 <= rec[2] <= LIMIT
                or any(type(v) is not bool for v in rec[3:])
                or sorted(rec[4:], reverse=True) != rec[4:]
                or (stage != "free" and not rec[4])
                or (stage in ("withdraw", "finish", "changed") and not rec[6])
                or (stage == "finish" and not rec[8])
                or (stage == "changed" and rec[7])
            ):
                raise ValueError("Corrupt stage")
        good = {i for i, v in enumerate(rows) if v[3] and v[1] == cases[i][3]}
        implied = {i for i, v in enumerate(rows) if v[3] and v[1] == cases[i][4]}
        scores[stage] = {
            "hits": good,
            "shifted": implied,
            "counts": [sum(r[j] for r in rows) for j in range(3, 9)],
            "pairs": sum({i, i + 1} <= good for i in range(0, len(rows), 2)),
        }
    return scores


def checked(name):
    doc = read(marker(name))
    if doc["config"] != config(name) or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed arithmetic comparison")
    return score(doc["data"], panel())


def run(name):
    cfg = config(name)
    data, cases = {}, panel()
    with server(
        m.large.path(BASE), fit.path(BASE, name), marker(name).with_suffix(".log"), cfg
    ) as engine:
        chars = "0123456789*=-. "
        if (
            engine.client.request("/detokenize", {"tokens": tokens(chars)})["content"]
            != chars
        ):
            raise ValueError("Incorrect arithmetic template")
        for stage in STAGES:
            records = []
            for j in range(0, len(cases), live.BATCH):
                part = cases[j : j + live.BATCH]
                inputs = [c[1] + tokens(c[2][stage]) for c in part]
                for case, resp in zip(
                    part, engine.complete(inputs, LIMIT), strict=True
                ):
                    text, _, _ = engine.decode(resp, LIMIT)
                    records.append(observe(case, stage, text, resp["tokens"]))
            data[stage] = records
    expected = score(data, cases)
    if cfg != config(name):
        raise ValueError("Changed arithmetic inputs")
    write(marker(name), {"config": cfg, "data": data, "digest": digest(data)})
    if checked(name) != expected:
        raise ValueError("Failed replay")
    for stage, rec in expected.items():
        print(stage, rec["counts"], len(rec["hits"]), len(rec["shifted"]), rec["pairs"])


def report():
    rows = []
    for name in ARMS:
        if not marker(name).exists():
            continue
        data = checked(name)
        good = data["finish"]["hits"]
        shifted = data["changed"]["shifted"]
        for stage, r in data.items():
            rows.append(
                row(
                    name,
                    stage,
                    *r["counts"],
                    len(r["hits"]),
                    r["pairs"],
                    len(r["shifted"]) if stage == "changed" else "–",
                    len(good & shifted) if stage == "changed" else "–",
                )
            )
    if not rows:
        return []
    return [
        "### Which intermediate balance restores the final answer?",
        "",
        "This [diagnostic](ACTIVATIONS.md#where-does-the-short-calculation-first-fail) lets each repair continue a partially supplied calculation on sixteen development problems. Free starts with no calculation. Multiply supplies the initial factors and equals sign. Withdraw also gives the product, the list of earlier withdrawals and the next equals sign. Finish also supplies the correct subtotal and last subtraction. Changed shifts the subtotal by three units while keeping the width fixed. The model has 128 tokens to complete its own answer without a forced closing marker.",
        "",
        "Closed counts finished work and a terminated response. The next five columns require the exact compact training prefix through each step, including any supplied part. A mismatch can reflect formatting. Correct checks the actual final answer independently. Follows counts answers implied by the changed subtotal. Switched also requires a correct answer on that same problem with the true subtotal.",
        "",
        "| File | Supplied | Closed | Factors | Product | List | Subtotal | Last expression | Correct /16 | Pairs /8 | Follows | Switched |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


if __name__ == "__main__":
    run(sys.argv[1])
