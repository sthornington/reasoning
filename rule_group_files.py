"""Freeze masks on selection, then replay the same removals on held-out decisions."""

import math
import sys

import rule_group_path as g
import rule_width_files as previous
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

b, q, m, mix, h = g.b, g.q, g.m, g.mix, g.h
ROOT = mix.ROOT / "groups"
PINS = {
    "selection": "cc61326e697d90341e0347e6cfaf0abcd93e79c3431b2d16b5752914a0edbe71",
    "check": "ab3dc50821fb392c47934ae4a72bb70f0744444ec2c39a5b1ab0dd73cb5af284",
}


class Study:
    def __init__(self, size, source, owner, parent):
        self.size, self.source, self.owner, self.PARENT = size, source, owner, parent
        self.ROOT = ROOT / size
        self.DONE = self.ROOT / "groups.json"
        self.ARMS = tuple(f"group-{size}-{mode}" for mode in g.MODES)
        self.reset = f"group-{size}-restored"
        self.CONTROLS = {
            name: (parent, mix.WIDE, *(other for other in self.ARMS if other != name))
            for name in self.ARMS
        }

    def job(self):
        from campaign import Work

        return Work(
            "rule-group-" + self.size,
            self.DONE,
            ("./torch-run", "rule_group_files.py", self.size),
            tuple(dict.fromkeys((self.source.DONE, self.owner.DONE, previous.DONE))),
        )

    def path(self, name):
        if name not in self.ARMS:
            raise ValueError("Unknown mask")
        return self.ROOT / (name + ".gguf")

    def model(self, name):
        return self.path(name).with_suffix(".base.gguf")

    def config(self):
        return {
            "version": 1,
            "parent": self.PARENT,
            "floor": g.FLOOR,
            "modes": list(g.MODES),
            "pins": PINS,
            "source": read(self.source.DONE)["digest"],
            "owner": read(self.owner.DONE)["digest"],
            "controls": read(previous.DONE)["digest"],
            "batch": m.BATCH,
        }

    def records(self, file=None):
        doc = read(file or self.DONE)
        data = doc["data"]
        if doc["config"] != self.config() or doc["digest"] != digest(data):
            raise ValueError("Changed groups trial")
        ref = self.owner.records()["files"][self.PARENT]
        validate(self, data, ref, self.source.records()["plans"])
        return data

    def checked(self, file=None):
        data = self.records(file)
        for name, v in data["files"].items():
            if (
                checksum(self.path(name)) != v["sha256"]
                or checksum(self.model(name)) != v["model"]
            ):
                raise ValueError("Changed packed weights")
        return data


small = m.files.ALIGNED[1]
STUDIES = (
    Study("half", mix.old.r.SOURCE, mix.old, mix.old.HALF[0]),
    Study("small", small, small, small.ARMS[0]),
)
ARMS = tuple(k for s in STUDIES for k in s.ARMS)


def masks(ref, plans):
    cuts = [b.cut.COUNT - w // b.cut.BLOCK for w in ref["widths"]]
    if len(cuts) != h.DEPTH or len(plans) != len(cuts):
        raise ValueError("Wrong depth")
    return cuts, [p[str(n)] for n, p in zip(cuts, plans, strict=True)]


def validate_path(record, cuts):
    sites = {str(i) for i, n in enumerate(cuts) if n}
    if set(record["cuts"]) != sites or any(
        len(v) != 2 for v in record["cuts"].values()
    ):
        raise ValueError("Missing causal comparison")
    for rows in [record["final"], *(r for v in record["cuts"].values() for r in v)]:
        if len(rows) != len(g.TASKS) or any(
            len(pair) != 2 or not all(0 <= v < math.inf for v in pair) for pair in rows
        ):
            raise ValueError("Invalid residual errors")


def validate_mask(mask, cuts):
    for n, v in zip(cuts, mask, strict=True):
        if (
            len(v) != n
            or v != sorted(set(v))
            or (n and (v[0] < 0 or v[-1] != b.cut.COUNT - 1))
        ):
            raise ValueError("Wrong physical mask")


def validate(study, data, ref, plans):
    cuts, original = masks(ref, plans)
    validate_mask(original, cuts)
    if set(data["files"]) != set(study.ARMS) or data["original"] != original:
        raise ValueError("Wrong mask family")
    validate_path(data["reference"], cuts)
    mix.validate(data["before"])
    mix.validate(data["wide"])
    models = {ref["model"]}
    for name, v in data["files"].items():
        validate_mask(v["mask"], cuts)
        if (
            v["model"] in models
            or v["mask"] == original
            or any(v[k] != ref[k] for k in ("widths", "adapter", "parameters", "bytes"))
        ):
            raise ValueError("Duplicated model or different cost")
        models.add(v["model"])
        if (
            v["adapter"] != study.path(name).stat().st_size
            or v["bytes"] - v["adapter"] != study.model(name).stat().st_size
        ):
            raise ValueError("Incorrect packed length")
        for stage in m.STAGES:
            validate_path(v[stage], cuts)
            mix.validate(v["tests"][stage])
        if v["selection"]["cuts"].keys() != v["check"]["cuts"].keys():
            raise ValueError("Changed replay")
        for i, n in enumerate(cuts):
            if n and v["mask"][i] == original[i]:
                for stage in m.STAGES:
                    a, z = v[stage]["cuts"][str(i)]
                    if a != z:
                        raise ValueError("Unchanged mask has an effect")


def book_for(full, cuts, mask):
    return [
        {0: layer[0], n: b.slice_layer(*layer[0], v, b.cut.BLOCK)}
        for layer, n, v in zip(full, cuts, mask, strict=True)
    ]


def experiment(study, engine, gg, src, parent, plans, controls):
    cuts, original = masks(parent, plans)
    validate_mask(original, cuts)
    params = dict(
        zip(
            mix.old.r.a.SITES, m.narrow.rank.original(gg, "cuda", "during"), strict=True
        )
    )
    full = [{0: (w, params.get(i))} for i, w in enumerate(q.core.remember(engine))]
    book = book_for(full, cuts, original)
    panels = mix.prepare(engine)
    if {k: digest(g.samples(v)) for k, v in panels.items()} != PINS:
        raise ValueError("Changed decision points")
    train = g.reference(engine, panels["selection"], book)
    g.check_replay(engine, book, train)
    frozen = {}
    for name, mode in zip(study.ARMS, g.MODES, strict=True):
        chosen, metrics = g.run_path(engine, book, train, cuts, original, mode=mode)
        validate_mask(chosen, cuts)
        frozen[name] = (chosen, metrics)
        print("Frozen", name, flush=True)
    del train

    check = g.reference(engine, panels["check"], book)
    g.check_replay(engine, book, check)
    _, baseline = g.run_path(engine, book, check, cuts, original, chosen=original)
    with b.change(engine, book, cuts):
        before = mix.measure(engine, panels["check"])
    if study.PARENT in controls and before != controls[study.PARENT]["check"]:
        raise ValueError("Changed reference answers")
    wide = controls[mix.WIDE]["check"]
    data = {
        "original": original,
        "reference": baseline,
        "wide": wide,
        "before": before,
        "files": {},
    }

    def measure():
        return {k: mix.measure(engine, examples) for k, examples in panels.items()}

    reader = gg.GGUFReader(str(src))
    base = m.narrow.config()
    for name, (mask, train_metrics) in frozen.items():
        _, held = g.run_path(engine, book, check, cuts, original, chosen=mask)
        current = book_for(full, cuts, mask)
        with b.change(engine, current, cuts):
            scores = measure()
            # A full uninterrupted forward must reproduce the final state errors
            # calculated by streaming one layer at a time.
            final = g.final_states(engine, panels["check"])
            if g.errors(final, check[2][-1]) != held["final"]:
                raise ValueError("Causal replay disagreed with final network")
        spec = [{str(n): v} for n, v in zip(cuts, mask, strict=True)]
        v = m.files.publish(
            study, gg, reader, engine, base, current, spec, name, cuts, measure
        )
        if v["tests"] != scores:
            raise ValueError("Reload changed answers")
        data["files"][name] = {
            **v,
            "mask": mask,
            "selection": train_metrics,
            "check": held,
        }
    with b.change(engine, book, [0] * h.DEPTH):
        if mix.measure(engine, panels["check"]) != wide:
            raise ValueError("Wide rollback failed")
    with b.change(engine, book, cuts):
        if mix.measure(engine, panels["check"]) != before:
            raise ValueError("Original mask rollback failed")
    return data


def run(study):
    import torch

    study.ROOT.mkdir(parents=True, exist_ok=True)
    cfg = study.config()
    source = study.source.checked()
    original = source if study.owner is study.source else study.owner.checked()
    ref = original["files"][study.PARENT]
    controls = previous.checked()["controls"]
    gg, src, sha, engine = mix.load_model()
    fingerprint = q.m.base.fingerprint(engine.model)
    with torch.no_grad():
        data = experiment(study, engine, gg, src, ref, source["plans"], controls)
    if (
        cfg != study.config()
        or checksum(src) != sha
        or q.m.base.fingerprint(engine.model) != fingerprint
    ):
        raise ValueError("Changed inputs or rollback")
    tmp = study.DONE.with_suffix(".pending.json")
    write(tmp, {"config": cfg, "digest": digest(data), "data": data})
    study.checked(tmp)
    tmp.replace(study.DONE)
    print(
        "Verified masks, causal replays, independent reloads and rollback",
        study.size,
        flush=True,
    )


if __name__ == "__main__":
    run(next(s for s in STUDIES if s.size == sys.argv[1]))
