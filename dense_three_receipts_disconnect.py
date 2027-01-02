"""Cross the last physical width reduction with disabling its learned adapter."""

import sys
from dataclasses import replace
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_receipts_trial as t
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
n, q, z = t.n, t.q, t.z
ROOT = q.ROOT / "disconnect"
ON, OFF, RESTORE = ORDER = ("on", "off", "restore")


def program(kind):
    s = t.b.program(kind)
    for a, b in [
        (
            "(llama_set_adapters_lora(ctx,",
            '(mode=="off" || llama_set_adapters_lora(ctx,',
        ),
        ('mode!="plain")', 'mode!="plain" && mode!="off")'),
    ]:
        if s.count(a) != 1:
            raise ValueError("Unexpected adapter connection")
        s = s.replace(a, b)
    return s


backend = isolated(n.runner.backend)
backend.ROOT, backend.SCRIPT, backend.program = ROOT / "native", SCRIPT, program
native = backend.native(n.runner.TOOLS)


@cache
def stage(model):
    if model not in n.MODELS:
        raise ValueError("Unknown width")
    s = isolated(t)
    s.ROOT = ROOT / model
    s.b = SimpleNamespace(native=native)
    s.LONG, s.RESTORE, s.ORDER = ON, RESTORE, ORDER
    s.variant = lambda a: z.FULL
    s.mode = lambda a: "off" if a == OFF else "plain"

    def config(device, a):
        if device != t.GPU:
            raise ValueError("Expected GPU")
        return {
            "script": checksum(SCRIPT),
            "trial": checksum(t.SCRIPT),
            "native": native.built(),
            "prompts": q.validate(),
            "body": z.export.engine().deployment(model)[1],
            "arm": a,
            "model": model,
            "rollback": read(t.marker(t.GPU, t.RESTORE))["digest"],
        }

    s.config = config
    return s


def checked(model, a, file=None):
    results = stage(model).checked(t.GPU, a, file)
    for split, v in results.items():
        base = t.checked(t.GPU, t.LONG)[split]
        if v[3][: len(v[1])] != base[3][: len(v[1])]:
            raise ValueError("Mismatched input")
        if model == z.f.MODEL and a != OFF and v[:5] != base[:5]:
            raise ValueError("Full model did not reproduce")
    return results


def run(model):
    s = stage(model)
    t.checked(t.GPU, t.RESTORE)
    for a in ORDER:
        d = s.marker(t.GPU, a)
        if not d.is_file():
            cfg = s.config(t.GPU, a)
            d.parent.mkdir(parents=True, exist_ok=True)
            with z.export.engine().active(model) as paths:
                doc = {k: s.episode(t.GPU, a, k, paths)[0] for k in q.TEST}

            def verify(tmp, arm=a):
                checked(model, arm, tmp)

            n.STORE.save(d, cfg, doc, verify)
        values = checked(model, a)
        print(
            "Verified adapter control",
            model,
            a,
            [
                (
                    sum(v for _, v in results[0].values()),
                    sum(not text.strip() for text, _, _ in results[1]),
                )
                for results in values.values()
            ],
            flush=True,
        )


def jobs():
    prev = t.b.job()
    yield replace(
        prev,
        key="receipts-open-disconnect",
        marker=native.BUILD,
        command=(*prev.command[:-1], SCRIPT.name, "build"),
        requires=(t.b.native.BUILD,),
    )
    start = n.z.trial.prior.job()
    for model in reversed(n.MODELS):
        yield replace(
            start,
            key="receipts-open-disable-" + model,
            marker=stage(model).marker(t.GPU, RESTORE),
            command=(*start.command[:-2], SCRIPT.name, model),
            requires=(native.BUILD, t.marker(t.GPU, t.RESTORE)),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["build"]:
            native.build()
            native.built()
        else:
            run(*sys.argv[1:])
