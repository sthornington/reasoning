"""Read the active width of block 13 in both the original and reduced deployments."""

from functools import cache
from pathlib import Path

import dense_three_narrow as fit
from dense_action_parent import isolated

prior = fit.local.runner
LOGIC, TOOLS = prior.KINDS
CPU = "cpu"
KINDS = (CPU, LOGIC, TOOLS)
SCRIPT = Path(__file__)
ROOT = fit.ROOT / "native"


def program(kind):
    if kind not in KINDS:
        raise ValueError("Unknown narrow runner")
    code = prior.program(LOGIC if kind == CPU else kind)
    changes = [
        (
            "    int stage=0;",
            f"""
    size_t intermediate(ggml_tensor *t) const {{
        const auto count=t->ne[0];
        check((count==hidden || count=={fit.WIDTH}) && channel[3]<count &&
              ggml_nelements(t)>=count && ggml_nelements(t)%count==0,
              "Wrong active channel count");
        return size_t(count);
    }}

    int stage=0;""",
        ),
        ("mask==1 ? width : hidden;", "mask==1 ? width : intermediate(t);"),
        (
            'check(t->ne[0]==hidden && ggml_nelements(t)>=hidden,"Wrong channel count");',
            "const size_t active=b.intermediate(t);",
        ),
        ("ggml_nelements(t)-hidden", "ggml_nelements(t)-active"),
        (
            "ggml_backend_tensor_get(t,z.data(),offset,sizeof(z));",
            "ggml_backend_tensor_get(t,z.data(),offset,sizeof(float)*active);",
        ),
    ]
    if kind == CPU:
        changes.append(("constexpr bool gpu=true;", "constexpr bool gpu=false;"))
    for old, new in changes:
        if code.count(old) != 1:
            raise ValueError("Unrecognized delivery engine " + old)
        code = code.replace(old, new)
    return code


@cache
def native(kind):
    z = isolated(prior.base.fresh.logic.native)
    z.ROOT = ROOT / kind
    z.EXE, z.BUILD = z.ROOT / "width", z.ROOT / "native.json"
    z.SCRIPT, z.program = SCRIPT, lambda: program(kind)
    built = z.built
    z.built = lambda file=z.BUILD: built(file)
    return z


def job():
    from campaign import Work

    return Work(
        "narrow-build",
        native(TOOLS).BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name),
        (fit.READY, prior.native(TOOLS).BUILD),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        for kind in KINDS:
            z = native(kind)
            z.build()
            z.built()
            print("Verified changing width", kind, flush=True)
