"""Export equal-cost numerical selections and replay the measured comparison."""

import sys
from pathlib import Path

import dense_card_numbers as n
from binding_portable import checksum
from width_study import read

u, c, m = n.u, n.c, n.m
ROOT = n.ROOT / "exports"
FILES, TEST = ROOT / "sizes.json", ROOT / "physical.json"
REFERENCES = (u.D, u.C, u.UNION)
ORDER = (*REFERENCES, *n.METHODS)


def placements(base, originals, choices):
    if set(choices) != set(n.METHODS):
        raise ValueError("Incomplete selection")
    aliases = {}
    owners = {}
    for owner in (*u.ARMS, *n.METHODS):
        layers = (choices if owner in n.METHODS else originals)[owner]
        u.shape(layers)
        if not set(base).issubset(layers):
            raise ValueError("Changed protected layers")
        first = owners.setdefault(tuple(layers), owner)
        if owner in n.METHODS:
            aliases[owner] = first
    return aliases


def paths(arm):
    if arm in (*u.ARMS, u.D, u.C):
        return u.paths(arm)
    if arm not in n.METHODS:
        raise ValueError("Unknown export")
    return ROOT / (arm + ".gguf"), ROOT / (arm + ".adapter.gguf")


def config():
    return {
        **u.config(),
        "exporter": checksum(Path(__file__)),
        "ranker": checksum(Path(n.__file__)),
        "fit": read(n.FIT)["digest"],
        "reference": read(u.DONE)["digest"],
    }


def design():
    choices = n.checked()[0]
    return choices, placements(n.d.base_layers(), u.plans(), choices)


def checked(file=FILES):
    data = c.load(file, config())
    choices, aliases = design()
    old = u.checked()
    if set(data) != set(choices):
        raise ValueError("Incomplete exports")
    seen = {v["model"]: v["layers"] for v in old.values()}
    for arm, owner in aliases.items():
        rec = data[arm]
        expected = u.shape(choices[arm])
        if (
            rec["owner"] != owner
            or any(rec[k] != v for k, v in expected.items())
            or rec["bytes"] != old[u.UNION]["bytes"]
            or rec["bytes"] != sum(f.stat().st_size for f in paths(owner))
            or seen.setdefault(rec["model"], rec["layers"]) != rec["layers"]
        ):
            raise ValueError("Invalid numerical deployment")
        if owner != arm:
            prior = old[owner] if owner in old else data[owner]
            if rec != {**prior, "owner": owner}:
                raise ValueError("Changed duplicate")
    return data


def verify(arm):
    if arm in REFERENCES:
        return u.verify(arm), paths(arm)
    rec = checked()[arm]
    files = paths(rec["owner"])
    if [checksum(x) for x in files] != [rec["model"], rec["adapter"]]:
        raise ValueError("Modified export")
    return rec, files


def build():
    import bit_tensors

    if FILES.exists():
        return checked()
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    choices, aliases = design()
    old = u.checked()
    gg = bit_tensors.library()
    parents = [gg.GGUFReader(str(path)) for path in u.s.verify(u.s.WIDE)]
    ids = u.p.keep_ids()
    data = {}
    for arm, owner in aliases.items():
        if owner != arm:
            prior = u.verify(owner) if owner in old else data[owner]
            data[arm] = {**prior, "owner": owner}
            continue
        rec = u.shape(choices[arm])
        files = paths(arm)
        model, adapter = [
            u.p.write_one(gg, parent, rec["widths"], ids, path, bool(j))
            for j, (parent, path) in enumerate(zip(parents, files, strict=True))
        ]
        size = sum(path.stat().st_size for path in files)
        if (
            model[1] + adapter[1] != rec["parameters"]
            or size != rec["payload"] + model[2]
            or not 0 <= model[2] <= 160
            or adapter[2]
        ):
            raise ValueError("Wrong deployment budget")
        data[arm] = {
            **rec,
            "owner": owner,
            "bytes": size,
            "model": model[0],
            "adapter": adapter[0],
        }
        print("Verified", arm, choices[arm], size, rec["parameters"], flush=True)
    u.s.verify(u.s.WIDE)
    c.save(FILES, cfg, data, checked)


def probe_config():
    return {
        **config(),
        "measurement": m.config(),
        "exports": read(FILES)["digest"],
        "gate": read(n.TEST)["digest"],
    }


def validate(data, original, aliases):
    if set(data) != set(ORDER) or data[u.D] != original:
        raise ValueError("Incomplete or changed physical reference")
    for arm in ORDER:
        m.validate(data[arm], 2 * n.N)
        owner = aliases.get(arm, arm)
        if owner in data and data[owner] != data[arm]:
            raise ValueError("Different response from the same deployment")
    return data


def replay(file=TEST):
    data = c.load(file, probe_config())
    return validate(data, n.checked(True)[1][0], design()[1])


def run():
    if TEST.exists():
        return replay()
    cfg = probe_config()
    xs = n.inputs()
    checked()
    n.checked(True)
    data = {}
    for arm in (*ORDER, *reversed(REFERENCES)):
        rec, files = verify(arm)
        rows = m.measure(files, xs, [0, 0], "numbers-export-" + arm, False)[0]
        if data.setdefault(arm, rows) != rows or verify(arm)[0] != rec:
            raise ValueError("Physical rollback failed")
        print(
            "Verified",
            arm,
            "quartets",
            sum(q[4] for q in n.metrics(xs[n.N :], rows[n.N :])),
            flush=True,
        )
    c.save(TEST, cfg, data, replay)


def jobs():
    from campaign import Work

    yield Work(
        "numbers-export", FILES, ("./run-block-cut", "--number-pack"), (n.FIT, u.DONE)
    )
    cmd = (*m.rank.g.c.d.job().command[:-2], "dense_number_pack.py", "probe")
    yield Work("numbers-physical", TEST, cmd, (FILES, n.TEST))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["probe"]:
            run()
        elif not sys.argv[1:]:
            build()
        else:
            raise ValueError("Invalid operation")
