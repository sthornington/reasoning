"""Map evidence factors across all blocks without changing generated states."""

import sys
from functools import cache
from pathlib import Path

import dense_three_record_order as panel
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
old = panel.old
ROOT = panel.ROOT / "depth"
TRAIN, HELD = panel.TRAIN, panel.data.HELD
N = TRAIN + 2 * HELD
LAYERS, D, FINAL = 15, old.source.W, old.source.D
STRIDE = (D * LAYERS + FINAL) * 4
REPEATS = tuple(range(2, N, 47))
CUTS = old.fit.cap.CUTS


def program(kind):
    src = old.program(kind)
    for before, after in (
        (
            "    int slot=-2;",
            """    int slot=-2;
    std::array<std::array<float,width>,15> layers;
    int count=0;""",
        ),
        (
            "    if(ask) return read || write || address || query || norm || gate || up;",
            """    bool layer=!std::strncmp(t->name,"l_out-",6);
    if(ask) return layer || read || write || address || query || norm || gate || up;
    if(layer) {
        int i=head.count++;
        check(i<15 && ("l_out-"+std::to_string(i))==t->name,
              "Wrong block order");
        auto &x=head.layers[i];
        auto n=ggml_nelements(t);
        check(t->type==GGML_TYPE_F32 && ggml_is_contiguous(t) &&
              t->ne[0]==width && n>=width && n%width==0,"Invalid residual site");
        ggml_backend_tensor_get(t,x.data(),(n-width)*sizeof(float),sizeof(x));
        if(!address && !write) return true;
    }""",
        ),
        (
            "            raw.write(reinterpret_cast<const char*>(bridge.state.data()),sizeof(bridge.state));",
            """            check(bridge.count==15,"Missing residual measurements");
            bridge.count=0;
            for(const auto &x:bridge.layers) {
                double n=0;
                for(float y:x) n+=double(y)*y;
                check(n>0 && std::isfinite(n),"Invalid layer state");
                raw.write(reinterpret_cast<const char*>(x.data()),sizeof(x));
            }
            raw.write(reinterpret_cast<const char*>(bridge.state.data()),sizeof(bridge.state));""",
        ),
    ):
        if src.count(before) != 1:
            raise ValueError("Unrecognized native control")
        src = src.replace(before, after)
    return src


backend = isolated(old.probe.runner.base.base)
backend.ROOT, backend.SCRIPT, backend.program = ROOT, SCRIPT, program
native = backend.native(old.probe.runner.LOGIC)
capture = isolated(old)
capture.ROOT, capture.SCRIPT, capture.native = ROOT / "samples", SCRIPT, native
capture.N, capture.STRIDE, capture.REPEATS = N, STRIDE, REPEATS
marker = capture.marker


@cache
def inputs():
    seq = panel.inputs() + panel.first.inputs()[-HELD:]
    if (
        len(set(map(tuple, seq))) != len(seq)
        or len(seq) != N
        or N + len(REPEATS) > 2400
    ):
        raise ValueError("Incorrect discovery or crossover rows")
    return seq


def config(c):
    return {
        **panel.capture_config(c),
        "program": checksum(SCRIPT),
        "runner": native.built(),
        "rows": digest(inputs()),
        "reference": read(panel.measurement.marker(c))["digest"],
        "widths": [D] * LAYERS + [FINAL],
    }


prior = capture.checked


def compare(raw, prior_state, count):
    for _ in range(count):
        raw.seek(D * LAYERS * 4, 1)
        end = raw.read(FINAL * 4)
        if len(end) != FINAL * 4 or end != prior_state.read(FINAL * 4):
            raise ValueError("Instrumentation changed the final features")


def checked(c, file=None):
    path = prior(c, file)
    with path.open("rb") as raw:
        for source, start, n in (
            (panel.measurement, 0, panel.N),
            (panel.first, panel.data.TRAIN, HELD),
        ):
            with source.checked(c).open("rb") as ref:
                ref.seek(start * FINAL * 4)
                compare(raw, ref, n)
    return path


capture.inputs, capture.config, capture.checked = inputs, config, checked


def build_job():
    from campaign import Work

    return Work(
        "evidence-depth-build",
        native.BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (old.native.BUILD,),
    )


def job(c):
    from campaign import Work

    return Work(
        "evidence-depth-" + c,
        marker(c),
        (*old.fit.cap.twin.job(old.fit.cap.twin.CUTS[0]).command[:-2], SCRIPT.name, c),
        (native.BUILD, panel.measurement.marker(c), panel.first.marker(c)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            native.build()
            native.built()
            print("Verified layer measurement runner")
        else:
            capture.ROOT.mkdir(parents=True, exist_ok=True)
            capture.run(sys.argv[1])
