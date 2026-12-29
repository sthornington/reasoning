"""Test whether the input and output factors of a signed edit transfer separately."""

import hashlib
import math
import sys

import rule_card_contrast as src
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

old, c = src.old, src.c
ROOT = src.ROOT / "port"
SITE = 22
MODES = ("copy", "input", "output", "refit", "reverse")
PARENTS = (old.HALF[1], old.FIXED[1])
SOURCE = src.ARMS[0]


class Study:
    def __init__(self, parent):
        if parent not in PARENTS:
            raise ValueError("Unknown recipient")
        self.PARENT = parent
        self.size = parent.split("-")[0]
        self.ROOT = ROOT / self.size
        self.DONE = self.ROOT / "port.json"
        self.ARMS = tuple("port-" + self.size + "-" + mode for mode in MODES)
        self.reset = "port-" + self.size + "-restored"
        copy, _, _, refit, reverse = self.ARMS
        self.CONTROLS = {
            k: (parent, c.mix.WIDE, SOURCE, *others)
            for k, others in zip(
                self.ARMS,
                ((reverse, refit), (copy, refit), (copy, refit), (copy,), (copy,)),
                strict=True,
            )
        }

    def path(self, name):
        if name not in self.ARMS:
            raise ValueError("Wrong recipient or edit")
        return self.ROOT / (name + ".gguf")

    def model(self, name):
        self.path(name)
        return old.model(self.PARENT)

    def job(self):
        from campaign import Work

        return Work(
            "rule-card-port-" + self.size,
            self.DONE,
            ("./torch-run", "rule_card_port.py", self.PARENT),
            (src.DONE, old.DONE),
        )

    def config(self):
        return {
            "version": 1,
            "source": read(src.DONE)["digest"],
            "recipient": self.PARENT,
            "original": read(old.DONE)["digest"],
            "layer": SITE,
            "procedure": src.config(),
        }

    def records(self, file=None):
        doc = read(file or self.DONE)
        data = doc["data"]
        if doc["config"] != self.config() or digest(data) != doc["digest"]:
            raise ValueError("Modified portability trial")
        verify(self, data, old.records(), src.records())
        return data

    def checked(self, file=None):
        data = self.records(file)
        if checksum(self.model(self.ARMS[0])) != data["files"][self.ARMS[0]][
            "model"
        ] or any(
            checksum(self.path(k)) != v["sha256"] for k, v in data["files"].items()
        ):
            raise ValueError("Changed portability deployment")
        return data


STUDIES = tuple(Study(k) for k in PARENTS)
ARMS = tuple(name for s in STUDIES for name in s.ARMS)


def layer_identity(gg, parent):
    keys = src.q.fit.down_lora.x.b.f.o.names(SITE)

    def collect(path, names):
        reader = gg.GGUFReader(str(path))
        out = {
            v.name: [
                int(v.tensor_type),
                list(map(int, v.shape)),
                hashlib.sha256(v.data).hexdigest(),
            ]
            for v in reader.tensors
            if v.name in names
        }
        if out.keys() != set(names):
            raise ValueError("Missing projection tensors")
        return out

    return digest(
        collect(old.model(parent), keys)
        | collect(old.path(parent), [keys[2] + k for k in (".lora_a", ".lora_b")])
    )


def load_factors(gg, file, alpha, device):
    import torch

    reader = gg.GGUFReader(str(file))
    if float(reader.fields[gg.Keys.Adapter.LORA_ALPHA].contents()) != alpha:
        raise ValueError("Changed adapter multiplier")
    tensors = {t.name: t.data for t in reader.tensors}
    if len(tensors) != 2 * len(old.r.a.SITES):
        raise ValueError("Incorrect adapter coverage")
    names = src.q.fit.down_lora.x.b.f.o.names
    return [
        (
            torch.from_numpy(tensors[names(i)[2] + ".lora_a"].copy()).to(device),
            torch.from_numpy(tensors[names(i)[2] + ".lora_b"].copy()).to(device),
        )
        for i in old.r.a.SITES
    ]


def extra(edited, base):
    """Extract the additional rank and check every other coefficient."""
    import torch

    i = old.r.a.SITES.index(SITE)
    row, column = edited[i][0][-1], edited[i][1][:, -1]
    expected = c.extend(base, row, column, site=SITE)
    if any(
        not torch.equal(x, y)
        for found, wanted in zip(edited, expected, strict=True)
        for x, y in zip(found, wanted, strict=True)
    ):
        raise ValueError("Edit also changed existing coefficients")
    return row, column


def combinations(source, refit):
    a, w = source
    x, y = refit
    if a.shape != x.shape or w.shape != y.shape:
        raise ValueError("Incompatible coordinates")
    return ((a, w), (x, w), (a, y), (x, y), (a, -w))


def describe(first, second):
    import torch

    def cos(a, b):
        a, b = a.double(), b.double()
        return float(torch.dot(a, b) / (a.norm() * b.norm()))

    return [cos(a, b) for a, b in zip(first, second, strict=True)]


def stamp(v):
    return hashlib.sha256(v.detach().contiguous().cpu().numpy().tobytes()).hexdigest()


def verify(test, data, original, source):
    parent = original["files"][test.PARENT]
    controls = data["before"]
    if (
        source["selected"] != SITE
        or set(data["files"]) != set(test.ARMS)
        or set(controls) != set(src.PANELS)
        or data["coordinate"] != data["recipient_coordinate"]
        or len(data["coordinate"]) != 64
        or len(data["cos"]) != 2
        or not all(abs(v) <= 1 + 1e-8 for v in data["cos"])
    ):
        raise ValueError("Unmatched coordinate or study")
    for k, rows in controls.items():
        c.check_rows(rows)
        if k in src.PANELS[:2] and rows != parent["tests"]["actions"][k]:
            raise ValueError("Changed recipient openings")
    expected = parent["widths"][SITE] + src.q.m.HIDDEN
    costs = set()
    fingerprints = set()
    for name, v in data["files"].items():
        if (
            v["site"] != SITE
            or v["widths"] != parent["widths"]
            or v["model"] != parent["model"]
            or v["parameters"] != parent["parameters"] + expected
            or not 0 < v["norm"] < math.inf
            or v["adapter"] != test.path(name).stat().st_size
            or v["bytes"] != test.model(name).stat().st_size + v["adapter"]
            or v["bytes"] - parent["bytes"] != 2 * expected
        ):
            raise ValueError("Changed rank or cost")
        for key in ("activation", "weight"):
            if set(v[key]) != set(src.PANELS):
                raise ValueError("Missing reserved wording")
            for rows in v[key].values():
                c.check_rows(rows)
        costs.add(v["bytes"])
        fingerprints.add(v["sha256"])
    if len(costs) != 1 or len(fingerprints) != len(MODES):
        raise ValueError("Duplicate or unequal deployment")
    copy, inp, out, refit, reverse = [data["files"][a] for a in test.ARMS]
    if (
        copy["factors"] != data["donor"]
        or refit["factors"] != data["fit"]
        or inp["factors"] != [data["fit"][0], data["donor"][1]]
        or out["factors"] != [data["donor"][0], data["fit"][1]]
        or reverse["factors"] != [data["donor"][0], data["negative"]]
        or reverse["norm"] != copy["norm"]
    ):
        raise ValueError("Incorrect factor provenance")


def study(test, engine, gg, original, source):
    import torch

    groups = src.inputs(engine.tok)
    train = c.mix.prepare(engine)["selection"]
    if src.m.openings(train) != groups["Select"]:
        raise ValueError("Different selection data")
    layout = original["layouts"][test.PARENT]
    base = original["files"][test.PARENT]
    coord = layer_identity(gg, src.PARENT)
    other = layer_identity(gg, test.PARENT)
    if layout[SITE] != 0 or coord != other:
        raise ValueError("Incompatible projection")
    donor = extra(
        load_factors(gg, src.path(SOURCE), 0, "cuda"),
        load_factors(gg, old.path(src.PARENT), 8, "cuda"),
    )
    params = load_factors(gg, old.path(test.PARENT), 8, "cuda")
    book = c.h.copies(engine, gg, source, all_masks=True)
    with src.b.change(engine, book, layout):
        row = src.fit_rows(engine, train, (SITE,))[SITE]
        column, _ = src.directions(engine, groups["Select"], (SITE,))[SITE]
    local = row, column
    factors = combinations(donor, local)
    print("Frozen source rank and independent refit", test.PARENT, flush=True)
    panels = {k: groups[k] for k in src.PANELS}
    with src.b.change(engine, book, layout):
        hold = c.measure(engine, panels)
    data = {
        "coordinate": coord,
        "recipient_coordinate": other,
        "before": hold,
        "donor": list(map(stamp, donor)),
        "negative": stamp(-donor[1]),
        "fit": list(map(stamp, local)),
        "cos": describe(donor, local),
        "files": {},
    }
    for k, (a, w) in zip(test.ARMS, factors, strict=True):
        v = src.deploy(
            engine,
            gg,
            book,
            layout,
            base,
            panels,
            hold,
            SITE,
            a,
            w,
            test.path(k),
            test.model(k),
        )
        x, y = extra(load_factors(gg, test.path(k), 0, "cuda"), params)
        if not torch.equal(a, x) or not torch.equal(w, y):
            raise ValueError("Wrong rank in exported adapter")
        data["files"][k] = {
            **v,
            "factors": [stamp(x), stamp(y)],
            "norm": float(x.float().norm() * y.float().norm()),
        }
        print("Verified factor identity, export and rollback", k, flush=True)
    return data


def run(test):
    import torch

    test.ROOT.mkdir(parents=True, exist_ok=True)
    cfg = test.config()
    original = old.checked()
    if src.checked()["selected"] != SITE:
        raise ValueError("Source site changed")
    source = old.r.SOURCE.checked()
    gg, file, sha, engine = c.mix.load_model()
    fingerprint = src.q.m.base.fingerprint(engine.model)
    with torch.no_grad():
        data = study(test, engine, gg, original, source)
    if (
        cfg != test.config()
        or checksum(file) != sha
        or src.q.m.base.fingerprint(engine.model) != fingerprint
    ):
        raise ValueError("Changed input or rollback failure")
    tmp = test.DONE.with_suffix(".pending.json")
    write(tmp, {"config": cfg, "digest": digest(data), "data": data})
    test.checked(tmp)
    tmp.replace(test.DONE)
    print("Verified transfer and both hybrids", test.PARENT, flush=True)


if __name__ == "__main__":
    run(STUDIES[PARENTS.index(sys.argv[1])])
