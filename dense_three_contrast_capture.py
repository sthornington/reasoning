"""Probe layer 12 at the model's own threshold, before any reply is generated."""

import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import dense_three_contrast_panel as panel
import dense_three_local_rule_write as f
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
ROOT = panel.ROOT / "views"
D = 528
ROW = struct.Struct("<530f")

FEATURES = """
    using Context=std::array<float,528>;
    Context condition() const {
        static_assert(span==176);
        const auto &x=cache[1];
        size_t j=pick(3);
        check(j<x.size(),"Absent threshold");
        Context u{};
        for(size_t k=0;k<span;++k) {
            if(j>=2) u[k]=x[j-2][k];
            if(j>=1) u[span+k]=x[j-1][k];
            for(size_t d=3;d<=5 && j>=d;++d)
                u[2*span+k]+=x[j-d][k]/3.0f;
        }
        return u;
    }
"""


def program(kind):
    if kind != f.LOGIC:
        raise ValueError("Training panel only")
    src = f.program(kind)
    name = "    void direction() {"
    if src.count(name) != 1:
        raise ValueError("Changed readout")
    src = src.replace(name, FEATURES + name)
    left = src.index("            best=bridge.choose(p,best);")
    right = src.index("        check(bool(raw)", left)
    return (
        src[:left]
        + """
            check(step==0 && bridge.timing==33,"Unexpected capture");
            auto u=bridge.condition();
            float meta[]={float(bridge.pick(3)),bridge.decision[23]};
            raw.write(reinterpret_cast<const char*>(u.data()),sizeof(u));
            raw.write(reinterpret_cast<const char*>(meta),sizeof(meta));
            break;
        }
"""
        + src[right:]
    )


backend = isolated(f.backend)
backend.ROOT, backend.SCRIPT, backend.program = ROOT, SCRIPT, program
native = backend.native(f.LOGIC)
stage = isolated(f.fit.s.cap.d.old)
stage.ROOT, stage.SCRIPT, stage.native = ROOT / "records", SCRIPT, native
stage.N, stage.STRIDE, stage.REPEATS = panel.N, ROW.size, tuple(range(2, panel.N, 23))
stage.fit = SimpleNamespace(
    cap=f.f.prior.old.time.cap, checked=f.checked, head=f.head, ROUTE=f.BOTH
)
marker = stage.marker
prior = stage.checked


def inputs():
    return [[0, 0, *x] for x in panel.checked()["train"]]


def config(c):
    return {
        "script": checksum(SCRIPT),
        "panel": read(panel.READY)["digest"],
        "native": native.built(),
        "cut": c,
        "baseline": read(f.marker(c))["digest"],
        "weights": checksum(f.head(c, f.BOTH)),
    }


def checked(c, file=None):
    path = prior(c, file)
    held = struct.unpack("<29f", f.head(c, f.BOTH).read_bytes()[-116:])
    with path.open("rb") as stream:
        for x in inputs():
            v = ROW.unpack(stream.read(ROW.size))
            pos, score = v[-2:]
            if not pos.is_integer() or not 0 <= pos < len(x) - 2:
                raise ValueError("Invalid cutoff")
            z = held[-1] + sum(held[k] * v[k * 6 + 3] for k in range(28))
            if abs(z - score) > 1e-5 * max(1, abs(z)):
                raise ValueError("Lost original decision score")
    return path


stage.config, stage.inputs, stage.checked = config, inputs, checked


def build():
    from campaign import Work

    return Work(
        "condition-capture-build",
        native.BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (f.native(f.LOGIC).BUILD,),
    )


def job(c):
    from campaign import Work

    return Work(
        "condition-capture-" + c,
        marker(c),
        (*f.fit.s.trace.job(c).command[:-2], SCRIPT.name, c),
        (native.BUILD, f.marker(c), panel.READY),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            native.build()
            native.built()
        else:
            stage.ROOT.mkdir(parents=True, exist_ok=True)
            stage.run(sys.argv[1])
