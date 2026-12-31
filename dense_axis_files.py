"""Repack the selected replacements and check their physical decision changes."""

import sys
from functools import cache
from pathlib import Path

import dense_axis_guard as g
import dense_number_pack as previous
from binding_portable import checksum
from width_study import read

a, u, m, c = g.a, g.u, g.m, g.c
ROOT = g.ROOT / "physical"
FILES, TEST = ROOT / "files.json", ROOT / "scores.json"
RULES = g.RULES
REF = u.UNION


def owners(wide, plans, old):
    if set(plans) != set(RULES):
        raise ValueError("Missing choice")
    pairs = a.exchanges(wide)
    seen = {}
    for k, r in old.items():
        seen.setdefault(tuple(r["layers"]), r.get("owner", k))
    by_rule = {}
    for rule in RULES:
        v = plans[rule]
        if a.mask(v) not in pairs:
            raise ValueError("Not one eligible exchange")
        by_rule[rule] = seen.setdefault(tuple(v), rule)
    return by_rule


def cfg():
    return {
        **u.config(),
        "driver": checksum(Path(__file__)),
        "choice_code": [checksum(Path(q.__file__)) for q in (g, a, previous)],
        "choice": read(g.FIT)["digest"],
        "prior": [read(k)["digest"] for k in (u.DONE, previous.FILES)],
    }


@cache
def design(fit, base, earlier):
    if [read(k)["digest"] for k in (g.FIT, u.DONE, previous.FILES)] != [
        fit,
        base,
        earlier,
    ]:
        raise ValueError("Changed selections")
    old = {**u.checked(), **previous.checked()}
    plans = g.checked()[0]
    return old, plans, owners(old[REF]["layers"], plans, old)


def files(k):
    if k not in RULES:
        return previous.paths(k)
    return ROOT / (k + ".gguf"), ROOT / (k + ".adapter.gguf")


def checked(path=FILES):
    spec = cfg()
    data = c.load(path, spec)
    old, plans, alias = design(spec["choice"], *spec["prior"])
    if set(data) != set(RULES):
        raise ValueError("Incomplete deployment")
    seen = {rec["model"]: rec["layers"] for rec in old.values()}
    for k in RULES:
        rec = data[k]
        source = alias[k]
        ref = u.shape(plans[k])
        if (
            any(rec[key] != v for key, v in ref.items())
            or rec["owner"] != source
            or rec["bytes"] != old[REF]["bytes"]
            or rec["parameters"] != old[REF]["parameters"]
            or rec["bytes"] != sum(f.stat().st_size for f in files(source))
            or seen.setdefault(rec["model"], rec["layers"]) != rec["layers"]
        ):
            raise ValueError("Invalid physical layout")
        if source != k and rec != {
            **(old[source] if source in old else data[source]),
            "owner": source,
        }:
            raise ValueError("Changed reused export")
    return data


def verify(k):
    if k in (u.D, u.C, u.UNION):
        return previous.verify(k)
    rec = checked()[k]
    paths = files(rec["owner"])
    if [checksum(f) for f in paths] != [rec["model"], rec["adapter"]]:
        raise ValueError("Replaced deployment")
    return rec, paths


def build():
    import bit_tensors

    if FILES.exists():
        return checked()
    ROOT.mkdir(parents=True, exist_ok=True)
    spec = cfg()
    old, plans, alias = design(spec["choice"], *spec["prior"])
    gg = bit_tensors.library()
    readers = [gg.GGUFReader(str(f)) for f in u.s.verify(u.s.WIDE)]
    keep = u.p.keep_ids()
    result = {}
    for k in RULES:
        source = alias[k]
        if source != k:
            existing = old[source] if source in old else result[source]
            if [checksum(f) for f in files(source)] != [
                existing["model"],
                existing["adapter"],
            ]:
                raise ValueError("Modified reused file")
            result[k] = {**existing, "owner": source}
            continue
        rec = u.shape(plans[k])
        paths = files(k)
        model, adapter = [
            u.p.write_one(gg, r, rec["widths"], keep, f, bool(j))
            for j, (r, f) in enumerate(zip(readers, paths, strict=True))
        ]
        size = sum(f.stat().st_size for f in paths)
        if (
            model[1] + adapter[1] != rec["parameters"]
            or size != rec["payload"] + model[2]
            or not 0 <= model[2] <= 160
            or adapter[2]
        ):
            raise ValueError("Wrong size")
        result[k] = {
            **rec,
            "owner": k,
            "model": model[0],
            "adapter": adapter[0],
            "bytes": size,
        }
        print("Verified", k, plans[k], rec["parameters"], size, flush=True)
    u.s.verify(u.s.WIDE)
    c.save(FILES, spec, result, checked)


def probe_cfg():
    return {
        **cfg(),
        "native": m.config(),
        "layouts": read(FILES)["digest"],
        "earlier": [read(k)["digest"] for k in (previous.TEST, g.joint.TEST)],
        "probe": read(g.TEST)["digest"],
    }


def validate(data, alias, union):
    if set(data) != {REF, *RULES} or data[REF][1] != union:
        raise ValueError("Missing arm or changed physical reference")
    for k, parts in data.items():
        if len(parts) != 2:
            raise ValueError("Missing check set")
        for rows in parts:
            m.validate(rows, a.N)
        owner = alias.get(k, k)
        if owner in data and data[owner] != parts:
            raise ValueError("Duplicate result changed")
    return data


def replay(path=TEST):
    ref = a.checked(a.BASE)[1][REF][a.N :]
    data = c.load(path, probe_cfg())
    alias = {k: r["owner"] for k, r in checked().items()}
    validate(data, alias, ref)
    cards = g.joint.checked()[2]
    previous_scores = previous.replay()
    for rule, owner in previous.design()[1].items():
        previous_scores.setdefault(owner, previous_scores[rule])
    for k, (values, _) in data.items():
        owner = alias.get(k, k)
        if owner in cards and values[: g.d.N] != cards[owner][g.d.N :]:
            raise ValueError("Physical card replay changed")
        if (
            owner in previous_scores
            and values[g.d.N :] != previous_scores[owner][g.n.N :]
        ):
            raise ValueError("Physical numeric replay changed")
    return data


def run():
    if TEST.exists():
        return replay()
    spec = probe_cfg()
    plans = g.checked(True)[0]
    info = checked()
    if plans != {k: v["layers"] for k, v in info.items()}:
        raise ValueError("Different selections")
    sets = (g.split(True), a.inputs()[a.N :])
    data = {}
    for k in (REF, *RULES, REF):
        rec, paths = verify(k)
        owner = rec.get("owner", k)
        if k != REF and owner in data:
            data[k] = data[owner]
            continue
        rows = [
            m.measure(paths, xs, [0, 0], f"axis-export-{k}-{i}", False)[0]
            for i, xs in enumerate(sets)
        ]
        if data.setdefault(k, rows) != rows or verify(k)[0] != rec:
            raise ValueError("Physical reference changed")
        print("Verified", k, g.costs(sets[0], rows[0], sets[1], rows[1]), flush=True)
    c.save(TEST, spec, data, replay)


def jobs():
    from campaign import Work

    yield Work(
        "axis-files", FILES, ("./run-block-cut", "--axis-pack"), (g.FIT, previous.FILES)
    )
    cmd = (*m.rank.g.c.d.job().command[:-2], "dense_axis_files.py", "probe")
    yield Work(
        "axis-export-check", TEST, cmd, (g.TEST, FILES, previous.TEST, g.joint.TEST)
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["probe"]:
            run()
        elif not sys.argv[1:]:
            build()
        else:
            raise ValueError("Unexpected arguments")
