"""Separate a work start from prefix following, on new, paired prompts only."""

import math
import subprocess
from pathlib import Path
from time import monotonic

import dense_scale_entry_trial as trial
import dense_scale_start as start
from binding_portable import checksum
from dense_channel_report import table
from followups import row
from skills_probe import digest
from width_study import read

t, c, d = trial.t, trial.c, trial.d
v, j, e = start.v, trial.j, d.e
READY = d.ROOT / "next.json"
SCRIPT = Path(__file__)
SEED = 1884562
WIDTH = 17
N = 64
BANDS = ((0, 1), (1, 2), (2, 4), (4, 8), (8, 17))
ORDER = (e.PARENT, e.FIT, *d.ARMS)
TITLE = "**How closely does the edited model follow the uncut work prefix?**"


def questions():
    fresh = t.generate(SEED)[t.s.TEST]
    used = {q.prompt for q in t.panel().study()[t.s.TEST]}
    if used.intersection(q.prompt for q in fresh):
        raise ValueError("Reused comparison")
    _, pairs = e.split(fresh, [[i] for i in range(len(fresh))], False)
    if len(pairs) != N:
        raise ValueError("Wrong new panel")
    return [q.prompt for q, _ in pairs]


def deploy(m):
    return e.x.deployment(m) if m in (e.PARENT, e.FIT) else d.deployment(m)


def config():
    return {
        "driver": checksum(SCRIPT),
        "design": checksum(e.SCRIPT),
        "questions": digest(questions()),
        "system": digest(t.panel().SYSTEM),
        "deploy": {m: deploy(m)[1] for m in ORDER},
        "policy": t.student().setup(c.BASE, t.LONG)[0],
        "interventions": read(d.READY)["digest"],
        "prior": read(trial.sealed().marker(c.RESET, t.LONG))["digest"],
    }


def complete(engine, seq, limit):
    out = []
    for k in range(0, len(seq), v.SLOTS):
        batch = seq[k : k + v.SLOTS]
        result = engine.complete(batch, limit, cache_prompt=False)
        for i, (p, r) in enumerate(zip(batch, result, strict=True)):
            ids = r["tokens"]
            if (
                r["index"] != i
                or r["truncated"]
                or len(ids) != r["tokens_predicted"]
                or not 1 <= len(ids) <= limit
                or (r["stop_type"] == "eos") != (ids[-1] == 2)
                or (
                    r["stop_type"] != "eos"
                    and (r["stop_type"] != "limit" or len(ids) != limit)
                )
                or 2 in ids[:-1]
                or any(type(q) != int or not 0 <= q < 131072 for q in ids)
                or len(p) + limit > v.e.pr.CONTEXT
            ):
                raise ValueError("Invalid prefix generation")
            out.append(tuple(ids))
    return out


def steps(paths):
    if not paths or len(paths) % 2:
        raise ValueError("Expected complete premise pairs")
    rows = []
    for i, path in enumerate(paths):
        for k, token in enumerate(path):
            if token in (2, 35):
                break
            rows.append((i, k))
    if not rows:
        raise ValueError("No active source tokens")
    return rows


def next_tokens(engine, ids, source):
    requests = []
    for i, k in steps(source):
        prefix = list(source[i][:k])
        requests.extend((ids[i] + prefix, ids[i ^ 1] + prefix))
    outputs = complete(engine, requests, 1)
    return [(a[0], b[0]) for a, b in zip(outputs[::2], outputs[1::2], strict=True)]


def metrics(source, base, paths, observed):
    indices = steps(source)
    if len(paths) != len(source):
        raise ValueError("Mismatched independent runs")
    out = [[0] * 12 for _ in BANDS]
    for (i, k), (u, y), (a, b) in zip(indices, base, observed, strict=True):
        slot = next(j for j, (lo, hi) in enumerate(BANDS) if lo <= k < hi)
        changed = u != y
        checks = [
            1,
            paths[i][: k + 1] == source[i][: k + 1],
            len(paths[i]) > k and not set(paths[i][: k + 1]).intersection((2, 35)),
            source[i][k] == u,
            a == u,
            a == 2,
            a == 35,
            changed,
            changed and a == u,
            changed and a == y,
            changed and a == u and b == y,
            changed and a == b,
        ]
        out[slot] = [k1 + k2 for k1, k2 in zip(out[slot], checks, strict=True)]
    return out


def checked(file=READY):
    data = j.c.load(file, config())
    if (
        set(data["metrics"]) != set(ORDER)
        or len(data["seconds"]) != len(ORDER) + 2
        or not all(math.isfinite(z) and 0 < z < 3600 for z in data["seconds"])
    ):
        raise ValueError("Missing replay or timing")
    donor = data["metrics"][e.PARENT]
    for m, rows in data["metrics"].items():
        for seq, truth, (lo, hi) in zip(rows, donor, BANDS, strict=True):
            (
                n,
                exact,
                active,
                same,
                match,
                end,
                close,
                change,
                right,
                wrong,
                both,
                fixed,
            ) = seq
            if (
                n > N * (hi - lo)
                or any(type(v) != int or not 0 <= v <= n for v in seq)
                or exact > active
                or end + close > n
                or change != truth[7]
                or n != truth[0]
                or same != truth[3]
                or right + wrong > change
                or both > right
                or fixed + both > change
                or right > match
                or m == e.PARENT
                and (exact != n or active != n or match != n or both != change or wrong)
            ):
                raise ValueError("Contradictory next-choice counts")
    if not 0 < donor[0][0] <= N:
        raise ValueError("Empty work comparison")
    return data


def run():
    if READY.exists():
        return checked()
    cfg = config()
    prefixes = None
    answers = {}
    times = []
    prompts = questions()
    for m in (*ORDER, e.FIT, e.PARENT):
        _, ref, paths = deploy(m)
        e.x.r.t.a.verify(ref, paths)
        model, adapter = paths
        with v.e.server(
            model,
            str(v.t.t.search.c.m.runtime.SERVER),
            slots=v.SLOTS,
            log=subprocess.DEVNULL,
            context_per_slot=v.e.pr.CONTEXT,
            adapter=adapter,
        ) as client:
            v.e.pr.check_template(client)
            v.t.t.search.criterion.verify_adapter(client, adapter)
            full = [client.tokens(t.panel().SYSTEM, p) for p in prompts]
            if any(z[-4:] != [34, 35, 6566, 1058] or len(z) > 512 for z in full):
                raise ValueError("Different template")
            ids = [z[:-3] for z in full]
            if prefixes is None:
                prefixes = ids
            if ids != prefixes:
                raise ValueError("Different prefix encoding")
            engine = v.e.pr.Portable(client, v.SLOTS, "deliberating")
            begin = monotonic()
            free = complete(engine, ids, WIDTH)
            source = answers[e.PARENT][0] if answers else free
            replay = next_tokens(engine, ids, source)
            times.append(monotonic() - begin)
            if m in answers and answers[m] != (free, replay):
                raise ValueError("First-choice run changed on reload")
            answers[m] = (free, replay)
            v.t.t.search.criterion.verify_adapter(client, adapter)
        e.x.r.t.a.verify(ref, paths)
        print(
            "Checked work choices",
            m,
            len(free),
            len(replay),
            round(times[-1], 2),
            flush=True,
        )
    records = {m: metrics(*answers[e.PARENT], *answers[m]) for m in ORDER}
    j.c.save(READY, cfg, {"metrics": records, "seconds": times}, checked)


def job():
    from campaign import Work

    return Work(
        "entry-next",
        READY,
        (*j.c.d.job().command[:-2], SCRIPT.name),
        (d.READY, trial.sealed().marker(c.RESET, t.LONG)),
    )


def report():
    if not READY.exists():
        return []
    doc = checked()
    rows = []
    for m in ORDER:
        for (lo, hi), counts in zip(BANDS, doc["metrics"][m], strict=True):
            label = str(hi) if hi - lo == 1 else f"{lo + 1}–{hi}"
            rows.append(row(m, label, *counts))
    return [
        TITLE
        + " [New draw](ACTIVATIONS.md#does-the-edit-recover-the-next-choice-or-only-suppress-stopping). Padded is the uncut 2.98B student. Count positions before its first end or close. Exact requires the entire unaided prefix through that choice to match. Active excludes early stops. The other columns give each model the same uncut prefix. Replay checks whether the uncut next prediction matches its original free choice. Match compares to that replay. Change counts positions where changing only the premise changes the uncut next prediction. On those positions Own and Other count agreement with either uncut choice, Both requires the correct match under both premises and Fixed counts identical student predictions. No task credit is awarded for reproducing a prefix.",
        "",
        *table(
            "File/Step/Count/Exact/Active/Replay/Match/End/Close/Change/Own/Other/Both/Fixed",
            rows,
            2,
        ),
    ]


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
