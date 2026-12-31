"""Measure causal transfer through the projected attention output into the suffix."""

import sys
from functools import cache
from pathlib import Path

import dense_route_exchange as base
from binding_portable import checksum
from width_study import read

a, j = base.a, base.j
SCRIPT = Path(__file__)
ROOT = base.ROOT / "attention"
ALL = (1 << 26) - 1
MID = 63 << 9
GROUPS = {"before": 63 << 3, "middle": MID, "after": 63 << 15, "outside": ALL ^ MID}
SINGLE = {str(i): 1 << i for i in range(26)}
MASKS = {"other": 0, "self": ALL, "all": ALL, **GROUPS, **SINGLE, "rollback": 0}
ORDER = ("target", *MASKS)


def source(w):
    text = base.source(w)
    helper = (
        SCRIPT.with_suffix(".inc")
        .read_text()
        .replace("MASKS", ",".join(map(str, MASKS.values())))
    )
    text = (
        text[: text.index("struct Transfer {")]
        + helper
        + text[text.index("struct Capture {") :]
    )
    for old, new in [
        ("        tap.control.apply(t,s);", ""),
        (
            "    if (ask) return match ||",
            """    const bool attention = tap.control.next<26 &&
        ("attn_out-"+std::to_string(tap.control.next))==t->name;
    if (attention) {
        if (!ask) tap.control.swap(t);
        return true;
    }
    if (ask) return match ||""",
        ),
        ("3+3*Transfer::total", "Transfer::stop"),
        ("state.control.arm=arm;", "state.control.arm=arm; state.control.next=0;"),
        ("p && state.count == 1", "p && state.count == 1 && state.control.next==26"),
    ]:
        if text.count(old) != 1:
            raise ValueError("Unknown transfer source")
        text = text.replace(old, new)
    return text


def decode(w, raw):
    unit = base.DIMS[w] * 4 + base.trace.REC.size
    stride = unit * len(ORDER)
    if len(raw) != stride * (48 + len(base.REPEATS)):
        raise ValueError("Wrong trace length")
    scores = []
    for i in range(48):
        parts = {
            k: raw[i * stride + h * unit : i * stride + (h + 1) * unit]
            for h, k in enumerate(ORDER)
        }
        if (
            parts["target"] != parts["all"]
            or parts["other"] != parts["self"]
            or parts["other"] != parts["rollback"]
        ):
            raise ValueError("All-layer exchange or rollback failed")
        current = {}
        for k, part in parts.items():
            z = base.trace.REC.unpack(part[-base.trace.REC.size :])
            value = list(z[4:6] + z[8:])
            base.trace.t.path.winner(value)
            current[k] = value
        scores.append(current)
    for i, old in enumerate(base.REPEATS, 48):
        if raw[i * stride : (i + 1) * stride] != raw[old * stride : (old + 1) * stride]:
            raise ValueError("Repeated trace changed")
    return scores


@cache
def stage():
    p = j.d.previous.isolate(base)
    p.ROOT, p.SCRIPT, p.BUILD = ROOT, SCRIPT, ROOT / "build.json"
    p.ORDER = ORDER
    raw_check = p.built
    p.built = lambda file=p.BUILD: raw_check(file)
    p.source, p.decode = source, decode
    prior = p.settings

    def plan(w):
        cfg, files, rows, ids = prior(w)
        cfg.update(record=read(base.marker(w))["digest"], runner=checksum(base.SCRIPT))
        return cfg, files, rows, ids

    p.settings = plan
    return p


def jobs():
    from campaign import Work

    p = stage()
    yield Work(
        "route-attention-build",
        p.BUILD,
        ("flock", ".local/action-fit.lock", "python3", "-B", SCRIPT.name, "build"),
        (base.BUILD,),
    )
    for w in base.DIMS:
        yield Work(
            "route-attention-" + w,
            p.marker(w),
            (*j.c.d.job().command[:-2], SCRIPT.name, w),
            (p.BUILD, base.marker(w), a.marker(w), base.src.READY),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            stage().build()
        else:
            stage().run(sys.argv[1])
