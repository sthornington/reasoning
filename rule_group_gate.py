"""Accept one equal-cost layer substitution only after testing the downstream decisions."""

import random
import sys
from statistics import fmean

import rule_group_files as f
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

b, q, h, m, mix = f.b, f.q, f.h, f.m, f.mix
SEED = 790253
LIMIT = 4.0
METHODS = ("joint", "isolated", "shuffle")


def score(rows):
    groups = mix.group(rows)
    return (
        len(f.g.paired(rows)),
        fmean(fmean(ok for _, ok in task) for task in groups.values()),
        fmean(
            fmean(max(-LIMIT, min(LIMIT, margin)) for margin, _ in task)
            for task in groups.values()
        ),
    )


def improves(current, candidate):
    if f.g.paired(current) - f.g.paired(candidate):
        return False
    return score(candidate) > score(current)


def select(sites, joint, isolated):
    eligible = set(sites)
    if (
        not eligible
        or len(sites) != len(eligible)
        or any(
            set(group) - eligible or len(group) != len(set(group))
            for group in (joint, isolated)
        )
    ):
        raise ValueError("Invalid layer alternatives")
    shuffle = random.Random(SEED).sample(sorted(eligible), len(joint))
    return dict(zip(METHODS, map(sorted, (joint, isolated, shuffle)), strict=True))


def decisions(survey, sites, frozen=None):
    """Reconstruct all decisions from interventions. A check must follow the frozen path."""
    base = current = survey["base"]
    mix.validate(base)
    taken = {k: [] for k in METHODS[:2]}
    if set(survey["effects"]) != set(map(str, sites)):
        raise ValueError("Missing comparison")
    for i in sites:
        pair = survey["effects"][str(i)]
        if set(pair) != set(taken):
            raise ValueError("Missing intervention")
        if not taken["joint"] and pair["joint"] != pair["isolated"]:
            raise ValueError("Identical context gave different interventions")
        for mode, before in (("joint", current), ("isolated", base)):
            after = pair[mode]
            mix.validate(after)
            use = improves(before, after) if frozen is None else i in frozen[mode]
            if use:
                taken[mode].append(i)
                if mode == "joint":
                    current = after
    chosen = select(sites, **taken)
    if frozen is not None and chosen != frozen:
        raise ValueError("Changed frozen selection")
    return chosen, current


class Study:
    def __init__(self, source):
        self.source = source
        self.size = source.size
        self.PARENT = source.PARENT
        self.alternative = source.ARMS[f.g.MODES.index("paired")]
        self.ROOT = source.ROOT / "gate"
        self.DONE = self.ROOT / "gate.json"
        self.ARMS = tuple(f"gate-{self.size}-{name}" for name in METHODS)
        self.reset = f"gate-{self.size}-restored"
        self.CONTROLS = {
            arm: (
                self.PARENT,
                self.alternative,
                mix.WIDE,
                *(v for v in self.ARMS if v != arm),
            )
            for arm in self.ARMS
        }

    def job(self):
        from campaign import Work

        return Work(
            "rule-group-gate-" + self.size,
            self.DONE,
            ("./torch-run", "rule_group_gate.py", self.size),
            (self.source.DONE,),
        )

    def path(self, arm):
        if arm not in self.ARMS:
            raise ValueError("Unknown layer selection")
        return self.ROOT / (arm + ".gguf")

    def model(self, arm):
        return self.path(arm).with_suffix(".base.gguf")

    def config(self):
        return {
            "version": 1,
            "source": read(self.source.DONE)["digest"],
            "alternative": self.alternative,
            "selection": mix.old.r.PIN,
            "methods": list(METHODS),
            "seed": SEED,
            "clip": LIMIT,
            "batch": m.BATCH,
        }

    def records(self, path=None):
        doc = read(path or self.DONE)
        data = doc["data"]
        if doc["config"] != self.config() or doc["digest"] != digest(data):
            raise ValueError("Changed layer selection")
        parent = read(self.source.DONE)
        if digest(parent["data"]) != parent["digest"]:
            raise ValueError("Changed source results")
        validate(self, data, parent["data"])
        return data

    def checked(self, path=None):
        data = self.records(path)
        for name, v in data["files"].items():
            if (
                checksum(self.model(name)) != v["model"]
                or checksum(self.path(name)) != v["sha256"]
            ):
                raise ValueError("Changed deployment")
        return data


STUDIES = tuple(Study(s) for s in reversed(f.STUDIES))
ARMS = tuple(k for s in STUDIES for k in s.ARMS)


def endpoints(study, source):
    ref = source["files"][study.alternative]
    original, paired = source["original"], ref["mask"]
    cuts = [len(v) for v in original]
    if len(cuts) != h.DEPTH or [b.cut.COUNT - n for n in cuts] != [
        w // b.cut.BLOCK for w in ref["widths"]
    ]:
        raise ValueError("Changed width")
    f.validate_mask(original, cuts)
    f.validate_mask(paired, cuts)
    return original, paired, cuts, sorted(mix.different(original, paired), reverse=True)


def validate(study, data, source):
    original, paired, cuts, sites = endpoints(study, source)
    ref = source["files"][study.alternative]
    choices, train = decisions(data["selection"], sites)
    _, check = decisions(data["check"], sites, choices)
    if (
        data["check"]["base"] != source["before"]
        or choices != data["choices"]
        or set(data["files"]) != set(study.ARMS)
        or data["files"][study.ARMS[0]]["tests"] != {"selection": train, "check": check}
    ):
        raise ValueError("Selection and deployment disagree")
    seen = {}
    for name, key in zip(study.ARMS, METHODS, strict=True):
        v = data["files"][name]
        mask = mix.flip(original, paired, choices[key])
        f.validate_mask(mask, cuts)
        if (
            v["mask"] != mask
            or any(v[k] != ref[k] for k in ("widths", "parameters", "bytes", "adapter"))
            or v["adapter"] != study.path(name).stat().st_size
            or (v["bytes"] != study.model(name).stat().st_size + v["adapter"])
        ):
            raise ValueError("Wrong mask or deployment cost")
        if set(v["tests"]) != set(m.STAGES):
            raise ValueError("Missing deployment test")
        for stage, result in v["tests"].items():
            mix.validate(result)
            if mask == original and result != data[stage]["base"]:
                raise ValueError("Original selection changed")
            if mask == paired and result != ref["tests"][stage]:
                raise ValueError("Paired endpoint changed")
        if seen.setdefault(tuple(choices[key]), v) != v:
            raise ValueError("Duplicated mask gave different files or predictions")
    if len({v["model"] for v in seen.values()}) != len(seen):
        raise ValueError("Different selections produced identical files")


def cache_inputs(engine, split, book, cuts):
    """Trace the original model once. Later edits never invalidate a lower input."""
    import torch

    body = q.core.backbone_of(engine)
    cache = []
    base = {k: [] for k in mix.SIZES}
    with b.change(engine, book, cuts):
        for key, j, batch in mix.batches(engine, split):
            pos = tuple(batch[1][:2])
            saved, hidden = h.replay.trace(body, (batch[0], pos))
            if not torch.equal(hidden, h.replay.suffix(body, saved, pos, 0)):
                raise ValueError("Original state changed in replay")
            cache.append((key, j, batch, pos, saved))
            base[key].extend(mix.margins(engine.model.lm_head(hidden).float(), batch))
    mix.validate(base)
    return cache, base


def comparison(engine, cache, base, other, cuts, site, later, *, alternative_cuts=None):
    """Replace the MLP on the same input, then compare to physical substitutions."""
    if any(j <= site for j in later):
        raise ValueError("Stale prefix")
    body = q.core.backbone_of(engine)
    current = mix.flip(base, other, later)
    target = cuts if alternative_cuts is None else alternative_cuts
    before = mix.flip(cuts, target, later)
    after = mix.flip(before, target, [site])
    result = {k: [] for k in mix.SIZES}
    probes = []
    with b.change(engine, current, before):
        hook = mix.patch(other[site][target[site]])
        with body.layers[site].mlp.register_forward_hook(hook):
            for key, j, batch, pos, saved in cache:
                hidden = h.replay.suffix(body, saved, pos, site)
                values = mix.margins(engine.model.lm_head(hidden).float(), batch)
                result[key].extend(values)
                if key in mix.PROBES and j == 0:
                    probes.append((batch, values))
    if len(probes) != len(mix.PROBES):
        raise ValueError("Missing physical check")
    with b.change(engine, mix.flip(current, other, [site]), after):
        for batch, observed in probes:
            if mix.margins(q.forward(engine, batch), batch) != observed:
                raise ValueError("Layer patch disagrees with physical weights")
    mix.validate(result)
    return result


def scan(engine, split, old, new, cuts, sites, frozen=None):
    cache, base = cache_inputs(engine, split, old, cuts)
    later, changes = [], {}
    current = base
    for i in sites:
        isolated = comparison(engine, cache, old, new, cuts, i, [])
        joint = (
            comparison(engine, cache, old, new, cuts, i, later) if later else isolated
        )
        changes[str(i)] = {"isolated": isolated, "joint": joint}
        accept = improves(current, joint) if frozen is None else i in frozen["joint"]
        if accept:
            later.append(i)
            current = joint
        print(
            "Layer",
            i,
            "selected" if accept else "kept original",
            len(f.g.paired(current)),
            flush=True,
        )
    del cache
    survey = {"base": base, "effects": changes}
    choices, rows = decisions(survey, sites, frozen)
    if sorted(later) != choices["joint"] or current != rows:
        raise ValueError("Inconsistent selection")
    for book, expected in ((mix.flip(old, new, later), current), (old, base)):
        with b.change(engine, book, cuts):
            if mix.measure(engine, split) != expected:
                raise ValueError("Full pass or rollback mismatch")
    return survey, choices


def experiment(study, gg, src, engine, source, cfg):
    original, paired, cuts, sites = endpoints(study, source)
    params = dict(
        zip(b.anchor.SITES, m.narrow.rank.original(gg, "cuda", "during"), strict=True)
    )
    full = [{0: (w, params.get(i))} for i, w in enumerate(q.core.remember(engine))]
    old = f.book_for(full, cuts, original)
    new = f.book_for(full, cuts, paired)
    panels = mix.prepare(engine)
    if {k: digest(f.g.samples(v)) for k, v in panels.items()} != f.PINS:
        raise ValueError("Changed split")
    checkpoint = study.ROOT / "selection.json"
    if checkpoint.exists():
        saved = read(checkpoint)
        train = saved["survey"]
        if saved["config"] != cfg or digest(train) != saved["digest"]:
            raise ValueError("Changed screening record")
        choices, rows = decisions(train, sites)
        for book, expected in (
            (old, train["base"]),
            (mix.flip(old, new, choices["joint"]), rows),
        ):
            with b.change(engine, book, cuts):
                if mix.measure(engine, panels["selection"]) != expected:
                    raise ValueError("Changed selection replay")
    else:
        train, choices = scan(engine, panels["selection"], old, new, cuts, sites)
        tmp = checkpoint.with_suffix(".pending.json")
        write(tmp, {"config": cfg, "survey": train, "digest": digest(train)})
        tmp.replace(checkpoint)
    print("Frozen layer choices", choices, flush=True)
    check, _ = scan(engine, panels["check"], old, new, cuts, sites, choices)
    if check["base"] != source["before"]:
        raise ValueError("Original decisions changed")
    data = {"selection": train, "check": check, "choices": choices, "files": {}}

    def measure():
        return {k: mix.measure(engine, v) for k, v in panels.items()}

    reader = gg.GGUFReader(str(src))
    base = m.narrow.config()
    with b.change(engine, new, cuts):
        if measure() != source["files"][study.alternative]["tests"]:
            raise ValueError("Alternative decisions changed")
    for name, mode in zip(study.ARMS, METHODS, strict=True):
        selected = choices[mode]
        mask = mix.flip(original, paired, selected)
        current = mix.flip(old, new, selected)
        with b.change(engine, current, cuts):
            scores = measure()
        spec = [{str(n): v} for n, v in zip(cuts, mask, strict=True)]
        v = m.files.publish(
            study, gg, reader, engine, base, current, spec, name, cuts, measure
        )
        if v["tests"] != scores:
            raise ValueError("Export changed the response")
        data["files"][name] = {**v, "mask": mask}
    with b.change(engine, old, cuts):
        if measure() != {k: data[k]["base"] for k in panels}:
            raise ValueError("Original rollback mismatch")
    with b.change(engine, full, [0] * h.DEPTH):
        if mix.measure(engine, panels["check"]) != source["wide"]:
            raise ValueError("Wider rollback mismatch")
    return data


def run(study):
    import torch

    study.ROOT.mkdir(parents=True, exist_ok=True)
    cfg = study.config()
    source = study.source.checked()
    gg, src, sha, engine = mix.load_model()
    fingerprint = q.m.base.fingerprint(engine.model)
    with torch.no_grad():
        data = experiment(study, gg, src, engine, source, cfg)
    if (
        cfg != study.config()
        or checksum(src) != sha
        or q.m.base.fingerprint(engine.model) != fingerprint
    ):
        raise ValueError("Inputs or model changed")
    tmp = study.DONE.with_suffix(".pending.json")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    study.checked(tmp)
    tmp.replace(study.DONE)
    print("Verified decisions, masks, exports and rollback", study.size, flush=True)


if __name__ == "__main__":
    run(next(s for s in STUDIES if s.size == sys.argv[1]))
