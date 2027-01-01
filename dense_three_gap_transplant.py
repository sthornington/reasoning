"""Move the seven frozen ranks to another comparison without training or relabeling."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_gap_fresh as fresh
import dense_three_gap_fresh_report as previous
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
cut, fit, prior = fresh.cut, fresh.fit, fresh.prior
parent, BASE = cut.gain.fit, cut.gain.CENTER
ROOT = fit.ROOT / "centered"
READY = ROOT / "transfer.json"
SMALL = fresh.repair.SMALL
ORDER = (BASE, *fresh.ORDER[1:])
PANEL = fresh.PANEL
ROWS = ("blk.13.ffn_gate.weight.lora_a", "blk.13.ffn_up.weight.lora_a")
TITLE = (
    "**Can the final repair transfer to a different comparison without fitting again?**"
)
ANCHOR = "can-the-final-repair-transfer-to-a-different-comparison-without-fitting-again"


def path(arm):
    if arm not in SMALL:
        raise ValueError("Unknown compact file")
    return ROOT / (arm + ".lora.gguf")


def config():
    return {
        "driver": checksum(SCRIPT),
        "replication": checksum(fresh.SCRIPT),
        "original": parent.deployment(BASE)[1],
        "repair": read(fit.READY)["digest"],
        "rows": list(ROWS),
    }


def checked(file=READY):
    files = cut.parent.STORE.load(file, config())
    if set(files) != set(SMALL) or len(set(files.values())) != len(SMALL):
        raise ValueError("Missing file or duplicate adapter")
    for arm, sha in files.items():
        if (
            sha != checksum(path(arm))
            or path(arm).stat().st_size != cut.ADAPTER.stat().st_size
        ):
            raise ValueError("Modified compact adapter")
    return files


def deployment(arm):
    if arm in (BASE, fit.RESET):
        return parent.deployment(BASE)
    path(arm)
    n, ref, files, v = fit.deployment(arm)
    return n, {**ref, "adapter": checked()[arm]}, (files[0], path(arm)), v


def transfer(raw, edits):
    out = bytearray(raw)
    last = 0
    for pos, old, new in sorted(edits):
        if (
            pos < last
            or len(old) != len(new)
            or old == new
            or out[pos : pos + len(old)] != old
        ):
            raise ValueError("Invalid or overlapping transplant")
        last = pos + len(old)
        out[pos:last] = new
    return bytes(out)


def prepare():
    if READY.exists():
        return checked()
    import bit_tensors

    gg = bit_tensors.library()
    verify = cut.depth.tr.r.t.a.verify
    cfg = config()
    ROOT.mkdir(exist_ok=True, parents=True)

    def tensors(spec):
        _, ref, files, _ = spec
        verify(ref, files)
        rd = gg.GGUFReader(str(files[1]))
        if rd.fields["adapter.lora.alpha"].contents() != 2:
            raise ValueError("Different scaling")
        return {a.name: a for a in rd.tensors}

    old, new = fit.deployment(fit.BASE), parent.deployment(BASE)
    a, b = tensors(old), tensors(new)
    if (
        old[1]["model"] != new[1]["model"]
        or set(a) != set(b)
        or {k for k in a if a[k].data.tobytes() != b[k].data.tobytes()} != set(ROWS)
        or any(
            t[k].data.shape != (4, 2816) or t[k].data.dtype.str != "<f2"
            for k in ROWS
            for t in (a, b)
        )
    ):
        raise ValueError("Unexpected difference between parents")
    files = {}
    for arm in SMALL:
        original = fit.deployment(arm)
        m = tensors(original)
        edits = [
            (int(m[k].data_offset), a[k].data.tobytes(), b[k].data.tobytes())
            for k in ROWS
        ]
        raw = original[2][1].read_bytes()
        path(arm).write_bytes(transfer(raw, edits))
        files[arm] = checksum(path(arm))
        n, ref, source, v = original
        saved = tensors((n, {**ref, "adapter": files[arm]}, (source[0], path(arm)), v))
        if set(saved) != set(m) or any(
            t.data.tobytes() != (b if k in ROWS else m)[k].data.tobytes()
            for k, t in saved.items()
        ):
            raise ValueError("Altered a frozen tensor")
    cut.parent.STORE.save(READY, cfg, files, checked)
    print(
        "Verified two rank-four projections and frozen repairs on",
        len(files),
        "adapters",
        flush=True,
    )


def replacement():
    z = fresh.repair.replacement()
    z.head = lambda arm: cut.head(cut.FULL)
    z.deployment, z.READY = deployment, READY
    return z


@cache
def stage():
    z = isolated(fresh)
    z.SCRIPT, z.ROOT, z.ORDER = SCRIPT, ROOT, ORDER
    z.fit = SimpleNamespace(BASE=BASE, deployment=deployment)
    z.requests = fresh.requests
    z.repair = SimpleNamespace(SCRIPT=SCRIPT, SMALL=SMALL, replacement=replacement)
    s = z.stage()
    original = s.config
    s.config = lambda p, arm: {
        **original(p, arm),
        "engine": checksum(fresh.SCRIPT),
        "pack": read(READY)["digest"],
    }
    return s


def marker(arm):
    return stage().marker(PANEL, arm)


def jobs():
    from campaign import Work

    yield Work(
        "late-transfer-build",
        READY,
        (
            "flock",
            ".local/budget-export.lock",
            "./run-block-cut",
            "--late-transfer",
            "build",
        ),
        (fit.READY, parent.READY),
    )
    deps = [
        READY,
        fresh.READY,
        fresh.marker(fit.RESET),
        fresh.DEST,
        prior.runner.BUILD,
        prior.control.runner.BUILD,
    ]
    for arm in ORDER:
        dest = marker(arm)
        yield Work(
            "late-transfer-" + arm,
            dest,
            (*cut.fit.t.j.c.d.job().command[:-2], SCRIPT.name, arm),
            tuple(deps),
        )
        deps.append(dest)


def milestones():
    yield marker(fit.RESET)


def report():
    if not marker(fit.RESET).exists():
        return []
    r = isolated(previous)
    r.TITLE, r.ANCHOR = TITLE, ANCHOR
    r.fit = SimpleNamespace(BASE=BASE, RESET=fit.RESET)
    r.run = SimpleNamespace(
        marker=marker,
        stage=stage,
        questions=fresh.questions,
        reference=fresh.reference,
        DEST=fresh.DEST,
        ORDER=ORDER,
        PANEL=PANEL,
        panel=fresh.panel,
    )
    if not fresh.DEST.is_file():
        raise ValueError("Missing teacher reference")
    return [line.replace("Thought", "Centered") for line in r.report()]


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        (arm,) = sys.argv[1:]
        if arm == "build":
            prepare()
        elif arm in ORDER:
            z = stage()
            z.runner.EXE = (
                prior.runner.EXE if arm in SMALL else prior.control.runner.EXE
            )
            z.run(PANEL, arm)
        else:
            raise ValueError("Unexpected transfer arm")
