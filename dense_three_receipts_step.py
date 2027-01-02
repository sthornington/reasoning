"""Cross the original and edited attention keys at the first generated token."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_receipts_replay as template
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
b, t, n = template.b, template.t, template.n
attention, f = template.fit.attention, b.fit.f
ROOT = b.p.ROOT / "step"
DONE = ROOT / "conditions" / "verified.json"
BASE, KEEP, SHAM = b.LATE, b.fit.KEEP, b.fit.SHAM
FIRST, NEXT, PLACEBO = ("opening", "later", "placebo")
SPLIT = {
    BASE: (BASE, BASE),
    FIRST: (KEEP, BASE),
    NEXT: (BASE, KEEP),
    PLACEBO: (SHAM, BASE),
}
ORDER = (*SPLIT, t.RESTORE)
KEYS = (n.D + 1) * f.RANK
COUNT, SIZE = f.COUNT + KEYS, f.SIZE + 4 * KEYS


def program(kind):
    return attention.k.patch(
        attention.program(kind),
        [
            (
                "std::vector<Vector> keys;",
                "std::vector<Vector> keys,later; std::vector<float> next_weights;",
            ),
            ("control>=0 && control<=2", "control==5 && carry==0 && layer==9"),
            (
                'check(in && in.peek()==EOF,"Bad attention payload");',
                r"""
        next_weights.resize(dim*(width+1));
        in.read(reinterpret_cast<char*>(next_weights.data()),4*next_weights.size());
        check(in && in.peek()==EOF,"Bad dual payload");
        for(float v:next_weights)check(std::isfinite(v),"Bad continuation weight");""",
            ),
            (
                "const float *w=weights.data()+which*dim*(width+1);",
                "const float *w=which==2 ? next_weights.data() : weights.data()+which*dim*(width+1);",
            ),
            (
                "for(const auto &v:prompt)keys.push_back(project(v,0));",
                r"""
        later.clear();
        for(const auto &v:prompt){
            keys.push_back(project(v,0));
            later.push_back(project(v,2));
        }""",
            ),
            (
                "keys.back().begin());",
                "keys.back().begin()); later.push_back(keys.back());",
            ),
            (
                "previous=std::move(scores);",
                r"""
        if(start){
            check(later.size()==keys.size(),"Missing second key set");
            keys.swap(later);
        }
        previous=std::move(scores);""",
            ),
        ],
    )


backend = isolated(n.runner.backend)
backend.ROOT, backend.SCRIPT, backend.program = ROOT / "native", SCRIPT, program
native = backend.native(n.runner.TOOLS)


def parents(a):
    return SPLIT[BASE if a == t.RESTORE else a]


def head(a):
    if a not in ORDER:
        raise ValueError("Unknown token condition")
    return DONE.with_name((BASE if a == t.RESTORE else a) + ".attention")


def payload(a):
    u, v = (b.head(x).read_bytes() for x in parents(a))
    start = f.HEADER.size
    end = start + 4 * KEYS
    if (
        any(
            len(x) != f.SIZE or f.HEADER.unpack_from(x) != f.flags(BASE) for x in (u, v)
        )
        or u[end:] != v[end:]
    ):
        raise ValueError("Expected identical query, stop and control fields")
    return f.HEADER.pack(*f.flags(BASE)[:3], 5) + u[start:] + v[start:end]


def config():
    b.fit.checked()
    return {
        "script": checksum(SCRIPT),
        "native": native.built(),
        "decoder": checksum(attention.SCRIPT),
        "template": checksum(template.SCRIPT),
        "fit": read(b.fit.DONE)["digest"],
        "modes": list(SPLIT),
    }


@cache
def verified(file=DONE):
    hashes = n.STORE.load(file, config())
    for a in SPLIT:
        if (
            checksum(head(a)) != hashes[a]
            or head(a).read_bytes() != payload(a)
            or head(a).stat().st_size != SIZE
        ):
            raise ValueError("Invalid token condition")
    return hashes


def build():
    native.build()
    if DONE.exists():
        return verified()
    cfg = config()
    DONE.parent.mkdir(exist_ok=True, parents=True)
    for a in SPLIT:
        head(a).write_bytes(payload(a))
    n.STORE.save(DONE, cfg, {a: checksum(head(a)) for a in SPLIT}, verified)


@cache
def stage(task):
    if task not in b.TASKS:
        raise ValueError("Unknown cases")
    m = isolated(template)
    m.SCRIPT, m.ORDER, m.PILOT = SCRIPT, ORDER, ORDER
    m.fit = SimpleNamespace(
        ONE=BASE,
        ROOT=ROOT,
        native=native,
        head=head,
        DONE=DONE,
        checked=verified,
        COUNT=COUNT,
        SIZE=SIZE,
    )
    return m.stage(task)


def validate(opening, continuation, actual):
    if opening[0] != actual[0]:
        raise ValueError("Different opening token")
    if actual[0] == continuation[0] and actual != continuation:
        raise ValueError("Different continuation from identical prefix")


def checked(task, device, a):
    values = stage(task).checked(device, a)
    first, later = (b.checked(task, device, x) for x in parents(a))
    for form, out in values.items():
        rows = len(out[1])
        for old in (first[form], later[form]):
            if out[3][:rows] != old[3][:rows]:
                raise ValueError("Prompt mismatch")
        for i in range(rows):
            validate(first[form][4][i][0], later[form][4][i][0], out[4][i][0])
        if a in (BASE, t.RESTORE) and task == b.MIXED and out[:5] != first[form][:5]:
            raise ValueError("Changed interactive control")
    return values


def run(task, device, a):
    stage(task).run(device, a)
    checked(task, device, a)


def jobs():
    from campaign import Work

    start = template.fit.job()
    yield replace(
        start,
        key="receipts-open-step-build",
        marker=DONE,
        command=(*start.command[:-1], SCRIPT.name),
    )
    start = n.z.trial.prior.job()
    prev = DONE
    for task in b.TASKS:
        for a in ORDER:
            dest = stage(task).marker(t.GPU, a)
            yield replace(
                start,
                key=f"receipts-open-step-{task}-{a}",
                marker=dest,
                command=(*start.command[:-2], SCRIPT.name, task, t.GPU, a),
                requires=(prev, b.stage(task).marker(t.GPU, t.RESTORE)),
            )
            prev = dest
    yield Work(
        "receipts-open-step-cpu",
        stage(b.REPEAT).marker(t.CPU, t.RESTORE),
        ("flock", ".local/step-receipts.lock", "python3", "-Bu", SCRIPT.name, t.CPU),
        (DONE, b.stage(b.REPEAT).marker(t.CPU, t.RESTORE)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if not sys.argv[1:]:
            build()
        elif sys.argv[1:] == [t.CPU]:
            for a in ORDER:
                run(b.REPEAT, t.CPU, a)
        else:
            run(*sys.argv[1:])
