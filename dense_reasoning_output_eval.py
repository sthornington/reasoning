"""Measure the effect of the last projection on decisions and autonomous tool calls."""

import math
from functools import cache
from pathlib import Path

import dense_reasoning_output_fit as fit
import dense_reasoning_transfer as repeat
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
b, r, edit = fit.b, fit.r, fit.edit
MODE = b.DIRECT
ROOT = fit.ROOT / "tests"
DONE = ROOT / "results.json"
INITIAL, OTHER = PANELS = ("initial", "repeat")


def cohort(panel):
    if panel not in PANELS:
        raise ValueError("Unknown evaluation")
    return b.test.cohort() if panel == INITIAL else repeat.cohort()


def original(panel, form):
    if panel == INITIAL:
        return b.checked(b.SMALL, form, MODE)
    return repeat.stage(repeat.BASE, form).checked(MODE)


@cache
def config():
    fit.checked()
    repeat.checked()
    return {
        "script": checksum(SCRIPT),
        "fit": read(fit.DONE)["digest"],
        "transfer": read(repeat.DONE)["digest"],
        "control": read(b.receipt(b.SMALL, MODE))["digest"],
        "panels": [cohort(p).validate() for p in PANELS],
        "teacher": [
            read(cohort(p).reference(s).marker(b.LONG))["digest"]
            for p in PANELS
            for s in b.FORMS
        ],
    }


@cache
def stage(panel, arm, form):
    if arm not in fit.ARMS or form not in b.FORMS:
        raise ValueError("Invalid endpoint")
    trial = isolated(b.ref)
    trial.ROOT = ROOT / panel / arm / form
    trial.panel = cohort(panel).reference(form).panel
    trial.config = lambda mode: {
        **config(),
        "panel": panel,
        "arm": arm,
        "form": form,
        "mode": mode,
    }
    return trial


def receipts(arm):
    result = []
    for panel in PANELS:
        for s in b.FORMS:
            trial = stage(panel, arm, s)
            trial.checked(MODE)
            result.append(read(trial.marker(MODE))["digest"])
    return result


def checked(file=None):
    doc = b.ref.STORE.load(file or DONE, config())
    if (
        set(doc) != {"swaps", "edits"}
        or set(doc["edits"]) != set(fit.ARMS)
        or set(doc["swaps"]) != {r.VERIFY, r.REPEAT}
    ):
        raise ValueError("Missing test")
    base = r.checked()
    for test in (r.VERIFY, r.REPEAT):
        swaps = doc["swaps"][test]
        if (
            set(swaps) != {"base", *(f"{fit.SITE}-{a}" for a in r.ORDER)}
            or swaps["base"] != base[test]["base"]
        ):
            raise ValueError("Unverified swap")
        for scores in [*swaps.values(), *(doc["edits"][arm][test] for arm in fit.ARMS)]:
            if len(scores) != len(r.pairs(test)) or not all(map(math.isfinite, scores)):
                raise ValueError("Invalid margin")
    for arm in fit.ARMS:
        v = doc["edits"][arm]
        if (
            set(v) != {r.VERIFY, r.REPEAT, "training", "receipts"}
            or v["receipts"] != receipts(arm)
            or len(v["training"]) != 2
            or any(
                type(x) is not int or not 0 <= x <= n
                for x, n in zip(v["training"], (408, 336), strict=True)
            )
        ):
            raise ValueError("Unverified endpoint")
    return doc


def run():
    import numpy as np
    import torch

    from rule_cross import signature

    if DONE.exists():
        return checked()
    cfg = config()
    if signature(b.SMALL) != b.SOURCES[b.SMALL]:
        raise ValueError("Changed original")
    torch.set_num_threads(3)
    engine = b.infer.Student(direct=True)
    engine.model.requires_grad_(False)
    model = r.network(engine)
    projection = model.layers[fit.SITE].mlp.down_proj.weight
    names = fit.orders(projection.device)
    answer_steps = fit.tokens.encoded(engine.tok)
    wrapper = b.Engine(engine)
    probe = isolated(r)
    probe.SITES = (fit.SITE,)
    scores = torch.from_numpy(
        np.fromfile(r.SCORES, dtype="<f4").reshape(2, r.DEPTH, r.WIDTH)
    )
    swaps = {s: probe.intervene(engine, scores, s) for s in (r.VERIFY, r.REPEAT)}
    expected = {s: r.checked()[s]["base"] for s in swaps}
    if edit.margins(engine) != expected:
        raise ValueError("Pre-edit mismatch")

    def measure():
        x, h, y, _ = fit.stream(model, engine.tok, answer_steps, {})
        logits = fit.losses(h, y, engine.model.lm_head.weight, model.norm)[0]
        return x, h, fit.pieces(logits, y, engine.tok.eos_token_id)

    x, h, base = measure()
    fitted = fit.checked()
    if base != fitted["base"]:
        raise ValueError("Different baseline")
    entries = {}
    for arm in fit.ARMS:
        w = fit.columns(arm, projection.device)
        with edit.apply(projection, names[arm], w) as actual:
            if actual != fitted["arms"][arm]["norm"]:
                raise ValueError("Different edit norm")
            new, _, train = measure()
            if not torch.equal(x, new):
                raise ValueError("Earlier features changed")
            margins = edit.margins(engine)
            for panel in PANELS:
                for form in b.FORMS:
                    trial = stage(panel, arm, form)
                    trial.ROOT.mkdir(exist_ok=True, parents=True)
                    trial.run(MODE, wrapper)
            entries[arm] = {**margins, "training": train, "receipts": receipts(arm)}
        if edit.margins(engine) != expected:
            raise ValueError("Failed margin rollback")
        print("Verified last projection", arm, base, train, flush=True)
    restored, hidden, counts = measure()
    if not torch.equal(h, hidden) or not torch.equal(x, restored) or counts != base:
        raise ValueError("Failed activation rollback")
    for panel in PANELS:
        form = b.FORMS[0]
        prompts = b.q.first(cohort(panel).panel(form))[: b.ref.BATCH]
        if (
            wrapper.generate(prompts, b.ref.limit(MODE))
            != original(panel, form)[1][: len(prompts)]
        ):
            raise ValueError("Original generation did not return")
    b.ref.STORE.save(DONE, cfg, {"swaps": swaps, "edits": entries}, checked)
    return checked()


def job():
    from campaign import Work

    return Work(
        "reasoning-output-eval",
        DONE,
        ("./torch-run", SCRIPT.name),
        (fit.DONE, repeat.DONE),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
