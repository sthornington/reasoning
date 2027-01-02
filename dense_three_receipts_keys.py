"""Capture full prompt keys at two depths and queries of the physically cut decoder."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path

import dense_three_receipts_trial as t
from binding_portable import checksum
from dense_action_parent import isolated

SCRIPT = Path(__file__)
q, z, n = t.q, t.z, t.n
ROOT = q.ROOT / "attend"
DONE = ROOT / "trace" / "verified.json"
SITES = (4, 9)
MAXLEN = 112
KEYS = len(SITES) * MAXLEN * n.D * 2
STRIDE = KEYS + t.b.STRIDE

SAVE = r"""
    if(p.save && (i==4 || i==9)) {
        check(n/width==p.length && p.length<=112,"Missing prompt positions");
        std::vector<float> row(n);
        ggml_backend_tensor_get(t,row.data(),0,n*sizeof(float));
        std::vector<ggml_fp16_t> half(112*width,0);
        ggml_fp32_to_fp16_row(row.data(),half.data(),n);
        p.save->write(reinterpret_cast<const char*>(half.data()),half.size()*2);
    }
"""


def patch(code, edits):
    for a, b in edits:
        if code.count(a) != 1:
            raise ValueError("Changed attention instrumentation: " + a)
        code = code.replace(a, b)
    return code


def program(kind):
    return patch(
        t.b.program(kind),
        [
            (
                "struct Probe {",
                "struct Probe { std::ostream *save=nullptr; int length=0;",
            ),
            ("    if(p.site==i) {", SAVE + "    if(p.site==i) {"),
            (
                'if(probe.exchange || capture) check(depth==15,"Need full body");',
                'check(capture && depth==11 && !gpu,"Expected CPU training");',
            ),
            (
                "write_int(int(gold.size()));",
                "probe.save=&raw; probe.length=int(ids.size());",
            ),
            (
                "token=gold.at(step);",
                "if(!step){ write_int(int(gold.size())); probe.save=nullptr; } token=gold.at(step);",
            ),
            ("for(int site:{10,14})", "for(int site:{9,10})"),
        ],
    )


backend = isolated(n.runner.backend)
backend.ROOT, backend.SCRIPT, backend.program = ROOT / "capture", SCRIPT, program
native = backend.native(n.runner.TOOLS)
runner = isolated(t.trace)
runner.b = sys.modules[__name__]


def config():
    return {
        "script": checksum(SCRIPT),
        "trial": checksum(t.SCRIPT),
        "driver": checksum(t.trace.SCRIPT),
        "tasks": q.validate(),
        "native": native.built(),
        "body": q.t.checked(q.t.GPU)[z.EDGE][0],
        "sites": list(SITES),
    }


@cache
def checked(file=DONE):
    if n.STORE.load(file, config()) != n.hashes(DONE):
        raise ValueError("Changed attention capture")
    count = len(q.training())
    ids, _, _ = n.check_rows(DONE, STRIDE, count)
    if ids != n.check_rows(t.trace.DONE, t.b.STRIDE, count)[0] or any(
        len(v) > MAXLEN for v in ids
    ):
        raise ValueError("Unmatched prompt tokens")
    with DONE.with_suffix(".bin").open("rb") as f:
        states = []
        for j in range(count):
            f.seek(j * STRIDE + KEYS)
            states.append(f.read(t.b.STRIDE))
    buf = b"".join(states)
    rows = list(t.trace.records(buf))
    old = t.trace.checked()[1]
    if [r[:3] for r in rows] != [r[:3] for r in old] or len(rows) != 4 * count:
        raise ValueError("Different training continuations")
    return ids, buf, rows


def run():
    if DONE.is_file():
        return checked()
    cfg = config()
    prompts, targets = zip(*q.training(), strict=True)
    with (
        z.export.engine().active(z.f.MODEL) as files,
        z.opened(files, z.EDGE) as (paths, body),
    ):
        if body != cfg["body"]:
            raise ValueError("Changed student")
        values = runner.execute(DONE, paths, prompts, "trace", targets)
    n.STORE.save(DONE, cfg, values, checked)
    print("Verified prompt keys", len(checked()[0]), len(checked()[2]), flush=True)


def jobs():
    a = t.b.job()
    yield replace(
        a,
        key="receipts-open-keys-build",
        marker=native.BUILD,
        command=(*a.command[:-1], SCRIPT.name, "build"),
        requires=(t.b.native.BUILD,),
    )
    b = t.trace.job()
    yield replace(
        b,
        key="receipts-open-keys",
        marker=DONE,
        command=(*b.command[:-1], SCRIPT.name),
        requires=(native.BUILD, t.trace.DONE),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["build"]:
            native.build()
            native.built()
        elif not sys.argv[1:]:
            run()
        else:
            raise ValueError("Unknown keys operation")
