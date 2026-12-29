"""Reallocate an exact channel budget using the two causal restoration orders."""

import math
import sys

import rule_handoff as h
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

m, q, r, b = h.m, h.q, h.r, h.b
PARENT = r.PARENT
ROOT = h.ROOT / "deploy"
DONE = ROOT / "study.json"
FIXED = ("depth-high", "depth-low")
HALF = ("half-high", "half-low")
ARMS = (*FIXED, *HALF)
reset = "depth-restored"
CONTROLS = {
    name: (
        PARENT,
        "during",
        "shield",
        *(
            k
            for k in ARMS
            if k != name
            and (
                k.split("-")[0] == name.split("-")[0]
                or k.split("-")[1] == name.split("-")[1]
            )
        ),
    )
    for name in ARMS
}


def job():
    from campaign import Work

    return Work(
        "rule-handoff-files", DONE, ("./torch-run", "rule_handoff_files.py"), (h.DONE,)
    )


def path(name):
    if name not in ARMS:
        raise ValueError("Invalid allocation")
    return ROOT / (name + ".gguf")


def model(name):
    return path(name).with_suffix(".base.gguf")


def config():
    return {
        "version": 1,
        "map": read(h.DONE)["digest"],
        "source": read(r.SOURCE.DONE)["digest"],
        "rank": m.files.RANK,
        "selection": m.files.ALIGNED_PIN,
    }


def pool(cut, n, adapter):
    return [i for i, v in enumerate(cut) if v == n and (i in r.a.SITES) == adapter]


def repayment(cut, base, screen):
    if set(screen) != {str(i) for i, n in enumerate(cut) if n == 9}:
        raise ValueError("Incomplete extra cuts")

    def order(i):
        return b.rank(base, screen[str(i)]), i

    return sorted(
        sorted(pool(cut, 9, True), key=order)[:4]
        + sorted(pool(cut, 9, False), key=order)[:2]
    )


def plan(cut, scores, payers):
    h.boundaries(cut)
    if not (
        len(payers) == len(set(payers)) == 6
        and all(cut[i] == 9 for i in payers)
        and sum(i in r.a.SITES for i in payers) == 4
    ):
        raise ValueError("Invalid repayment")
    out = {"payment": [18 if i in payers else n for i, n in enumerate(cut)]}
    for name in ARMS:

        def take(n, adapter, count, name=name):
            order = sorted(
                pool(cut, n, adapter), key=lambda layer: (-scores[layer], layer)
            )
            return order[:count] if name.endswith("high") else order[-count:]

        if name in FIXED:
            sites = take(18, True, 2) + take(18, False, 1)
            out["unpaid-" + name] = [0 if i in sites else n for i, n in enumerate(cut)]
            prior = out["payment"]
        else:
            sites = (
                take(18, True, 3)
                + take(18, False, 1)
                + take(9, True, 3)
                + take(9, False, 2)
            )
            prior = cut
        out[name] = [0 if i in sites else n for i, n in enumerate(prior)]
        if sum(out[name]) != (234 if name in FIXED else 117):
            raise ValueError("Wrong deletion count")
    for x, y in (FIXED, HALF):

        def costs(z):
            return sum(z), sum(z[i] for i in r.a.SITES)

        if (
            out[x] == out[y]
            or costs(out[x]) != costs(out[y])
            or x in FIXED
            and costs(out[x]) != costs(cut)
        ):
            raise ValueError("Unmatched allocation")
    return out


def openings(engine, batches):
    result = {}
    for label, groups in batches.items():
        result[label] = []
        for batch in groups:
            z = q.forward(engine, batch)
            result[label].extend(
                h.f.metrics(z, batch[1][2], z[:, m.c.FACT] - z[:, m.c.WEB])
            )
    return result


def study(engine, gg, src, source, maps):
    inputs = m.files.aligned(b.inputs(engine.tok))
    if digest(inputs) != m.files.ALIGNED_PIN:
        raise ValueError("Changed answers")
    tasks = {k: b.batches(engine, g) for k, g in inputs.items()}
    commands = {
        key: [
            q.pack(engine, rows[j : j + m.BATCH]) for j in range(0, len(rows), m.BATCH)
        ]
        for key, rows in h.inputs(engine.tok).items()
    }
    cut = h.drops(source)
    copies = h.copies(engine, gg, source, all_masks=True)

    def measure():
        return {
            "actions": openings(engine, commands),
            "answers": {k: b.choice.measure(engine, v) for k, v in tasks.items()},
        }

    def assembled(d):
        with b.change(engine, copies, d):
            return measure()

    refs = {"during": assembled([0] * h.DEPTH), PARENT: assembled(cut)}
    screen = {}
    for i, n in enumerate(cut):
        if n != 9:
            continue
        alone = cut.copy()
        alone[i] = 18
        with b.change(engine, copies, alone):
            screen[str(i)] = b.choice.measure(engine, tasks["selection"])
        print("Measured extra cut", i, flush=True)
    payers = repayment(cut, refs[PARENT]["answers"]["selection"], screen)
    layouts = plan(cut, h.step_scores(maps["Select"], cut), payers)
    files = {}
    base = m.narrow.config()
    for name, d in layouts.items():
        scores = assembled(d)
        if name not in ARMS:
            refs[name] = scores
            continue
        v = m.files.publish(
            sys.modules[__name__],
            gg,
            src,
            engine,
            base,
            copies,
            source["plans"],
            name,
            d,
            measure,
        )
        if v["tests"] != scores:
            raise ValueError("Export did not reproduce measured decisions")
        files[name] = v
    if refs["during"] != assembled([0] * h.DEPTH):
        raise ValueError("Rollback failed")
    return {"screen": screen, "layouts": layouts, "files": files, "controls": refs}


def validate_tests(tests):
    if set(tests["answers"]) != set(b.STAGES) or set(tests["actions"]) != set(h.PANELS):
        raise ValueError("Missing skill")
    for rows in tests["answers"].values():
        m.files.validate_scores(rows)
    for rows in tests["actions"].values():
        if len(rows) != 48 or not all(
            len(v) == 3 and all(map(math.isfinite, v)) and v[2] in (0, 1) for v in rows
        ):
            raise ValueError("Invalid opening")


def records(file=None):
    doc = read(file or DONE)
    data = doc["data"]
    if doc["config"] != config() or doc["digest"] != digest(data):
        raise ValueError("Changed experiment")
    source = r.SOURCE.records()
    parent = source["files"][PARENT]
    maps = h.checked()
    controls = data["controls"]
    cut = h.drops(source)
    if (
        controls["during"]["answers"] != source["baseline"]
        or controls[PARENT]["answers"] != parent["tests"]
    ):
        raise ValueError("Different baseline responses")
    for label, table in maps.items():
        for name, key in ((PARENT, "Prefix"), ("during", "Tail")):
            if controls[name]["actions"][label] != table["0"][key]:
                raise ValueError("Changed baseline decisions")
    for rows in data["screen"].values():
        m.files.validate_scores(rows)
    payers = repayment(cut, parent["tests"]["selection"], data["screen"])
    layouts = plan(cut, h.step_scores(maps["Select"], cut), payers)
    if (
        data["layouts"] != layouts
        or set(data["files"]) != set(ARMS)
        or set(controls) != {PARENT, "during", *(k for k in layouts if k not in ARMS)}
    ):
        raise ValueError("Different site selection")
    for tests in controls.values():
        validate_tests(tests)
    base = m.narrow.config()
    for name, v in data["files"].items():
        validate_tests(v["tests"])
        sizes = [m.files.cut.COUNT - n for n in layouts[name]]
        widths = [s * m.files.cut.BLOCK for s in sizes]
        cost = b.f.cost(base, sizes)
        n = m.files.RANK * sum(widths[i] + q.m.HIDDEN for i in r.a.SITES)
        if (
            v["widths"] != widths
            or v["adapter"] != path(name).stat().st_size
            or v["bytes"] != model(name).stat().st_size + v["adapter"]
            or not 0 <= v["bytes"] - v["adapter"] - cost["bytes"] < 256
            or v["parameters"] != cost["parameters"] + n
        ):
            raise ValueError("Wrong file or budget")

    def cost_key(v):
        return v["bytes"], v["parameters"], v["adapter"]

    if (
        len({cost_key(parent), *(cost_key(data["files"][k]) for k in FIXED)}) != 1
        or len({cost_key(data["files"][k]) for k in HALF}) != 1
    ):
        raise ValueError("Unequal comparison")
    return data


def checked(file=None):
    data = records(file)
    for name, v in data["files"].items():
        if checksum(model(name)) != v["model"] or checksum(path(name)) != v["sha256"]:
            raise ValueError("Changed files")
    return data


def run():
    import torch

    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    source = r.SOURCE.checked()
    maps = h.checked()
    gg = q.m.base.tensors.library()
    src, _ = q.m.layer_trial.file_info(r.a.MODEL)
    sha = m.narrow.config()["parent"]
    engine, _ = q.m.load_deployed(gg, q.m.base.decode(gg, src, sha))
    before = q.m.base.fingerprint(engine.model)
    with torch.no_grad():
        data = study(engine, gg, gg.GGUFReader(str(src)), source, maps)
    if (
        before != q.m.base.fingerprint(engine.model)
        or checksum(src) != sha
        or cfg != config()
    ):
        raise ValueError("Original changed")
    tmp = DONE.with_suffix(".pending.json")
    write(tmp, {"config": cfg, "digest": digest(data), "data": data})
    checked(tmp)
    tmp.replace(DONE)
    print("Verified fixed and half-return files", flush=True)


if __name__ == "__main__":
    run()
