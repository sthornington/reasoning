"""Write the isolated and sequential width choices at two equal-cost budgets."""

import math
import sys

import rule_budget_map as b
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

cut, q, narrow, anchor = b.cut, b.q, b.narrow, b.anchor
PIN = "492a0339427848def880569ada11860edf7650c13a8f3c547e6d5b86a8ef8895"
MODES = ("alone", "joint")
RANK = 4


class Study:
    PARENT = "during"

    def __init__(self, budget):
        if budget not in b.BUDGETS:
            raise ValueError("Unknown budget")
        self.budget = budget
        self.ROOT = narrow.ROOT / f"budget{budget}"
        self.DONE = self.ROOT / "allocations.json"
        self.ARMS = tuple(f"budget{budget}-{k}" for k in MODES)
        self.reset = f"budget{budget}-restored"
        common = (self.PARENT, "shield", "slice")
        self.CONTROLS = {self.ARMS[0]: common, self.ARMS[1]: (*common, self.ARMS[0])}

    def path(self, name):
        if name not in self.ARMS:
            raise ValueError("Unknown file")
        return self.ROOT / (name + ".gguf")

    def model(self, name):
        return self.path(name).with_suffix(".base.gguf")

    def job(self):
        from campaign import Work

        return Work(
            f"rule-budget-{self.budget}",
            self.DONE,
            ("./torch-run", "rule_budget_files.py", str(self.budget)),
            (narrow.DONE, b.t.DONE, anchor.DONE),
        )

    def config(self):
        return {
            "version": 1,
            "source": narrow.config(),
            "training": digest([b.supplements(), b.choice.examples()]),
            "inputs": PIN,
            "sites": anchor.SITES,
            "pairs": list(map(list, b.pairs())),
            "budget": self.budget,
            "options": list(map(list, b.OPTIONS[self.budget])),
            "rank": RANK,
        }

    def records(self, path=None):
        doc = read(path or self.DONE)
        cfg = self.config()
        data = doc["data"]
        if cfg != doc["config"] or digest(data) != doc["digest"]:
            raise ValueError("Changed allocation record")
        validate(self, data, cfg["source"])
        for name, record in data["files"].items():
            if (
                self.path(name).stat().st_size != record["adapter"]
                or self.model(name).stat().st_size + record["adapter"]
                != record["bytes"]
            ):
                raise ValueError("File size mismatch")
        return data

    def checked(self, path=None):
        data = self.records(path)
        for name, record in data["files"].items():
            if (
                checksum(self.model(name)) != record["model"]
                or checksum(self.path(name)) != record["sha256"]
            ):
                raise ValueError("File changed")
        return data


STUDIES = tuple(map(Study, b.BUDGETS))
ARMS = tuple(a for s in STUDIES for a in s.ARMS)


def validate_scores(scores):
    if set(scores) != set(b.SKILLS):
        raise ValueError("Unmatched skills")
    for rows in scores.values():
        if len(rows) != b.SIZE or not all(
            type(ok) is bool and 0 <= loss < math.inf for ok, loss in rows
        ):
            raise ValueError("Malformed response score")


def validate(study, data, source):
    baseline, trials, plans = data["baseline"], data["trials"], data["plans"]
    if (
        set(baseline) != set(b.STAGES)
        or len(trials) != len(b.pairs())
        or set(data["files"]) != set(study.ARMS)
    ):
        raise ValueError("Incomplete intervention")
    for rec, old in zip(plans, narrow.layout(), strict=True):
        if set(rec) != set(map(str, b.DEPTHS)) or rec["9"] != old:
            raise ValueError("Starting cut changed")
        for n, v in rec.items():
            if (
                len(v) != int(n)
                or v != sorted(set(v))
                or not set(v) < set(range(cut.COUNT))
                or v
                and not set(old) <= set(v)
            ):
                raise ValueError("Unexpected group deletion")
    for v in baseline.values():
        validate_scores(v)
    for j, trial in enumerate(trials):
        for k in MODES:
            for v in trial[k]:
                validate_scores(v)
        if (j == 0 and trial["alone"] != trial["joint"]) or trial["choice"] != [
            b.best(baseline["selection"], trial[k]) for k in MODES
        ]:
            raise ValueError("Choice changed")
    sizes = set()
    for r, name in enumerate(study.ARMS):
        item = data["files"][name]
        drop = b.layout(study.budget, [z["choice"][r] for z in trials])
        widths = [(cut.COUNT - n) * cut.BLOCK for n in drop]
        cost = b.f.cost(source, [w // cut.BLOCK for w in widths])
        additional = RANK * sum(widths[i] + q.m.HIDDEN for i in anchor.SITES)
        if (
            widths != item["widths"]
            or item["parameters"] != cost["parameters"] + additional
            or not 0 <= item["bytes"] - item["adapter"] - cost["bytes"] < 256
            or set(item["tests"]) != set(b.STAGES)
        ):
            raise ValueError("Unmatched budget")
        sizes.add((item["bytes"], item["adapter"], item["parameters"]))
        for score in item["tests"].values():
            validate_scores(score)
        if (
            r == 1
            and item["tests"]["selection"]
            != trials[-1]["joint"][trials[-1]["choice"][1]]
        ):
            raise ValueError("Selection not reproduced")
    if len(sizes) != 1:
        raise ValueError("Different deployment costs")


def publish(study, gg, src, engine, source, copies, plans, name, drops, measure):
    layers = [
        {name: {"drop": plan[str(n)]}} for plan, n in zip(plans, drops, strict=True)
    ]
    counts = [cut.COUNT - n for n in drops]
    cost = b.f.cost(source, counts)
    sha = cut.export(
        gg, src, cost, layers, name, keep=counts, destination=study.model(name)
    )
    weights = [copies[i][drops[i]][1] for i in anchor.SITES]
    saved = q.fit.down_lora.export(
        gg, study.path(name), weights, layers=anchor.SITES, alpha=2 * RANK
    )
    book = q.m.base.decode(gg, study.model(name), sha)
    with b.f.apply(engine, book, saved, sites=anchor.SITES):
        tests = measure()
    adapter = study.path(name).stat().st_size
    print("Verified deployment", name, cost["parameters"], flush=True)
    return {
        "bytes": study.model(name).stat().st_size + adapter,
        "parameters": cost["parameters"]
        + sum(v.numel() for pair in saved for v in pair),
        "adapter": adapter,
        "widths": [n * cut.BLOCK for n in counts],
        "sha256": checksum(study.path(name)),
        "model": sha,
        "tests": tests,
    }


def experiment(study, gg, engine, src, source):
    tokens = b.inputs(engine.tok)
    if digest(tokens) != PIN:
        raise ValueError("Unexpected calibration data")
    batches = {k: b.batches(engine, v) for k, v in tokens.items()}
    train = batches["selection"]

    def measure():
        return {k: b.choice.measure(engine, v) for k, v in batches.items()}

    wide = b.core.remember(engine)
    parent = narrow.rank.original(gg, "cuda", study.PARENT)
    weights = dict(zip(anchor.SITES, parent, strict=True))
    with q.fit.attach(engine, anchor.SITES, parent):
        plans = b.group_map(engine, wide, weights, train)
        base, replay = b.cache(engine, train)
        baseline = measure()
        if base != baseline["selection"]:
            raise ValueError("Changed initial decisions")
    copies = [
        {
            n: b.slice_layer(w, weights.get(i), plans[i][str(n)], cut.BLOCK)
            for n in {0, *[d for opt in b.OPTIONS[study.budget] for d in opt]}
        }
        for i, w in enumerate(wide)
    ]
    trials = b.survey(engine, copies, train, base, replay, study.budget)
    del replay
    files = {}
    for idx, name in enumerate(study.ARMS):
        drops = b.layout(study.budget, [r["choice"][idx] for r in trials])
        with b.change(engine, copies, drops):
            expected = measure()
        record = publish(
            study, gg, src, engine, source, copies, plans, name, drops, measure
        )
        if record["tests"] != expected:
            raise ValueError("Reload changed the assembled intervention")
        files[name] = record
    with q.fit.attach(engine, anchor.SITES, parent):
        if measure() != baseline:
            raise ValueError("Rollback failed")
    return {"plans": plans, "trials": trials, "baseline": baseline, "files": files}


def run(study):
    import torch

    study.ROOT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    cfg = study.config()
    source = cfg["source"]
    gg = q.m.base.tensors.library()
    src, _ = q.m.layer_trial.file_info(anchor.MODEL)
    book = q.m.base.decode(gg, src, source["parent"])
    engine, _ = q.m.load_deployed(gg, book)
    before = q.m.base.fingerprint(engine.model)
    with torch.no_grad():
        data = experiment(study, gg, engine, gg.GGUFReader(str(src)), source)
    if (
        cfg != study.config()
        or q.m.base.fingerprint(engine.model) != before
        or checksum(src) != source["parent"]
    ):
        raise ValueError("Original changed")
    tmp = study.DONE.with_suffix(".pending.json")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    study.checked(tmp)
    tmp.replace(study.DONE)
    print("Verified two allocations", study.budget, flush=True)


if __name__ == "__main__":
    run(next(s for s in STUDIES if s.budget == int(sys.argv[1])))
