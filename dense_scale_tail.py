"""Exchange earlier and last positions between physical cuts at the intact tail."""

import math
import sys
from pathlib import Path

import dense_scale_location_pack as b
from binding_portable import checksum
from skills_probe import digest
from width_study import read

u, d, c, j = b.u, b.d, b.c, b.j
z = u.z
SCRIPT = Path(__file__)
ROOT = z.ROOT / "exchange" / "padded"
EXE = ROOT / "tail"
BUILD = ROOT / "build.json"
BANK = ROOT / "bank.bin"
REFERENCE = "padded"
ORDER = (
    "base",
    "self",
    "early",
    "last",
    "full",
    "other-early",
    "other-last",
    "opposite",
    "reset",
)
FILES = (REFERENCE, "fit", u.LAST, u.ALIGNED, u.WRONG, u.FREE)
N = 144
DUP = (0, 17, 24, 39, 48, 63)


def marker(m):
    if m not in FILES:
        raise ValueError("Unknown file")
    return ROOT / (m + ".json")


def source():
    code = c.trace.source()
    for old, new in [
        ("constexpr int dim = 3072,", f"constexpr int dim = {z.WIDTH},"),
        (
            "struct Capture {",
            SCRIPT.with_suffix(".inc").read_text()
            + "\nstruct Capture {\n    Boundary control;",
        ),
        (
            "        tap.site++;",
            "        if (s==45) tap.control.apply(t);\n        tap.site++;",
        ),
        ("argc == 5", "argc == 7"),
        (
            "    Capture state;",
            '    Capture state; state.control.open(argv[5],std::string(argv[6])=="collect");',
        ),
        (
            "        state.count = 0;",
            """        state.control.begin(j,n);
        for(int arm=0;arm<(state.control.write?1:9);++arm) {
        state.control.arm=arm;
        state.count = 0;""",
        ),
        (
            "        raw.write(reinterpret_cast<const char *>(state.last.data()), sizeof(state.last));",
            "",
        ),
        ("        if (j == 0 ||", "        }\n        if (j == 0 ||"),
        ("    raw.close();", "    state.control.finish();\n    raw.close();"),
    ]:
        if code.count(old) != 1:
            raise ValueError("Unrecognized native block")
        code = code.replace(old, new)
    return code


def build_config():
    return {
        "host": checksum(SCRIPT),
        "source": digest(source()),
        "parent": c.trace.built(),
    }


def built(file=BUILD):
    out = j.c.load(file, build_config())
    if out["sha"] != checksum(EXE) or EXE.with_suffix(".cpp").read_text() != source():
        raise ValueError("Changed probe")
    return out


def build():
    if BUILD.exists():
        return built()
    ROOT.mkdir(exist_ok=True, parents=True)
    path = EXE.with_suffix(".cpp")
    path.write_text(source())
    z.RUNNER.build(path, EXE)
    j.c.save(BUILD, build_config(), {"sha": checksum(EXE)}, built)


def requests():
    items = [x for x, _ in z.samples(z.HELD)]
    held = u.f.steps.d.checked()[u.f.HISTORY :]
    lookup = {tuple(x): i for i, (x, _) in enumerate(held)}
    opposite = [held[lookup[tuple(x)] ^ 8][0] for x in items[48:]]
    items += opposite
    if len(items) != N or len(set(map(tuple, items))) != N:
        raise ValueError("Different held set")
    for left, right in zip(opposite[::2], opposite[1::2], strict=True):
        z.locations(left, right)
    return items + [items[2 * i + h] for i in DUP for h in (0, 1)]


def settings(m):
    marker(m)
    w, ref, paths = (
        d.original(REFERENCE)
        if m == REFERENCE
        else (d if m == "fit" else b).deployment(m)
    )
    if m == REFERENCE:
        padded = d.checked()["refs"]["fit"]
        if (
            ref["bytes"] != d.original("pair")[1]["bytes"]
            or ref["adapter"] != d.original("padded")[1]["adapter"]
            or padded["parameters"] != d.PARAMETERS
        ):
            raise ValueError("Unmatched adapter capacity")
    return (
        {
            "script": checksum(SCRIPT),
            "probe": built(),
            "ref": ref,
            "inputs": digest(requests()),
            "mode": m,
            "parent": None if m == REFERENCE else read(marker(REFERENCE))["digest"],
        },
        w,
        paths,
    )


def parse(raw, ref):
    stride = z.WIDTH * 4 + c.trace.REC.size
    order = ORDER if ref is not None else ("base",)
    n = len(order) * stride
    if len(raw) != n * (N + 2 * len(DUP)):
        raise ValueError("Incomplete intervention")
    data = []
    for i in range(N):
        blocks = {
            arm: raw[i * n + h * stride : i * n + (h + 1) * stride]
            for h, arm in enumerate(order)
        }
        if ref is not None and (
            blocks["base"] != blocks["self"]
            or blocks["base"] != blocks["reset"]
            or blocks["full"] != ref[i * stride : (i + 1) * stride]
            or blocks["opposite"] != ref[(i ^ 1) * stride : ((i ^ 1) + 1) * stride]
        ):
            raise ValueError("Failed self, full, opposite or rollback")
        scores = {}
        for arm, block in blocks.items():
            row = list(c.trace.REC.unpack(block[-c.trace.REC.size :]))
            if not all(map(math.isfinite, row)):
                raise ValueError("Invalid scores")
            c.trace.winner(row)
            scores[arm] = row
        data.append(scores)
    for h, i in enumerate(DUP):
        offset = N + 2 * h
        if raw[offset * n : (offset + 2) * n] != raw[2 * i * n : (2 * i + 2) * n]:
            raise ValueError("Unstable matched pair")
    return data


def decode(m, file):
    ref = None if m == REFERENCE else marker(REFERENCE).with_suffix(".bin").read_bytes()
    return parse(file.read_bytes(), ref)


def checked(m, file=None, verify=False):
    doc = j.c.load(file or marker(m), settings(m)[0])
    raw = marker(m).with_suffix(".bin")
    if not 0 < doc["seconds"] < 3600 or len(doc["rows"]) != N:
        raise ValueError("Invalid sample")
    if verify and (
        doc["rows"] != decode(m, raw)
        or doc["sha"] != checksum(raw)
        or doc["bank"] != checksum(BANK)
    ):
        raise ValueError("Different bank or replay")
    return doc


def run(m):
    dest = marker(m)
    if dest.is_file():
        return checked(m, verify=True)
    cfg, w, paths = settings(m)
    d.r.t.a.verify(cfg["ref"], paths)
    prompts = requests()
    save = m == REFERENCE
    bank = BANK.with_suffix(".pending") if save else BANK
    if not save:
        checked(REFERENCE, verify=True)
    tmp, sec = c.base.native.execute(
        w, paths, prompts, EXE, dest, extra=(bank, "collect" if save else "apply")
    )
    if bank.stat().st_size != sum(map(len, prompts)) * z.WIDTH * 4:
        raise ValueError("Bad transfer size")
    data = {
        "rows": decode(m, tmp),
        "seconds": sec,
        "sha": checksum(tmp),
        "bank": checksum(bank),
    }
    d.r.t.a.verify(cfg["ref"], paths)
    if save:
        bank.replace(BANK)
    elif data["bank"] != checked(REFERENCE)["bank"]:
        raise ValueError("Bank mutated")
    tmp.replace(dest.with_suffix(".bin"))
    j.c.save(dest, cfg, data, lambda file: checked(m, file, True))
    print("Verified tail exchange", m, len(prompts), round(sec, 2), flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "scale-tail-build",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name),
        (c.trace.BUILD,),
    )
    for m in FILES:
        deps = [BUILD, d.READY, u.f.steps.d.READY, u.r.origin.marker(u.r.t.WIDE)]
        if m != REFERENCE:
            deps.append(marker(REFERENCE))
        if m not in (REFERENCE, "fit"):
            deps.extend([b.READY, u.TEST])
        yield Work(
            "scale-tail-" + m,
            marker(m),
            (*j.c.d.job().command[:-2], SCRIPT.name, m),
            tuple(deps),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) == 1:
            build()
        else:
            run(sys.argv[1])
