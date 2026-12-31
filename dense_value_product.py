"""Test the two learned mechanisms together inside one reloaded GGUF adapter."""

import sys
from functools import cache
from pathlib import Path

import dense_polar_trial as polar
import dense_value_trial as trial
from binding_portable import checksum
from followups import row
from width_study import read

lesson, fit = trial.lesson, trial.fit
c = lesson.c
old = polar.driver(polar.training.LARGE)
source = old.paired(True)
REVERSE = "negative"
ORDER = (fit.ZERO, fit.CENTER, REVERSE, fit.SHAM)
START = "**Can the citation and comparison improvements coexist in one student?**"


def before(k):
    return k + "-" + old.fit.PRODUCT


def marker(k, arm):
    if arm in (before(k), trial.TEACHER):
        return source.marker(arm)
    if arm not in ORDER:
        raise ValueError("Unknown composition")
    return lesson.root(k) / ("product-" + arm + ".json")


def done(k):
    return lesson.root(k) / "composition.json"


def path(k, arm):
    if arm not in ORDER:
        raise ValueError("Unknown fit")
    return marker(k, arm).with_suffix(".gguf")


def cfg(k):
    return {
        "study": checksum(Path(__file__)),
        "fit": read(fit.done(k))["digest"],
        "old": read(old.fit.marker(k))["digest"],
        "writer": checksum(Path("rule_vote_rank.py")),
        "original": read(marker(k, before(k)))["digest"],
        "layout": k,
    }


def combine(product, original, edited, reverse=False):
    import numpy as np

    if product.keys() != original.keys() or any(
        not name.endswith((".lora_a", ".lora_b"))
        or ".ffn_" not in name
        or name not in edited
        or v.dtype != np.float16
        or original[name].shape != v.shape
        or edited[name].shape != v.shape
        or edited[name].tobytes() != original[name].tobytes()
        for name, v in product.items()
    ):
        raise ValueError("Unexpected change to a feed-forward layer")
    new = product.copy()
    for j in range(1, 26):
        for suffix, shape in (("a", (4, 3072)), ("b", (1024, 4))):
            name = f"blk.{j}.attn_v.weight.lora_{suffix}"
            v = edited[name]
            if v.shape != shape or v.dtype != np.float16 or not np.isfinite(v).all():
                raise ValueError("Bad value correction")
            new[name] = -v if reverse and suffix == "b" else v
    if set(new) != set(edited):
        raise ValueError("Additional weights")
    return new


def checked(k, file=None):
    record = c.load(file or done(k), cfg(k))
    if (
        set(record) != set(ORDER)
        or len(set(record.values())) != len(ORDER)
        or any(
            checksum(path(k, m)) != sha
            or path(k, m).stat().st_size != fit.path(k, fit.CENTER).stat().st_size
            for m, sha in record.items()
        )
    ):
        raise ValueError("Different composition")
    return record


def prepare(k):
    import bit_tensors
    from rule_vote_rank import save_adapter

    if done(k).is_file():
        return checked(k)
    gg = bit_tensors.library()

    def matrices(file):
        reader = gg.GGUFReader(str(file))
        if float(reader.fields[gg.Keys.Adapter.LORA_ALPHA].contents()) != 8:
            raise ValueError("Changed adapter scale")
        return {t.name: t.data for t in reader.tensors}

    verified = fit.verified(k)
    old.fit.checked(k)
    _, (_, joint) = lesson.cap.stage(k).prior.pack.verify(k)
    if checksum(joint) != verified["adapter"]:
        raise ValueError("Changed parent")
    original = matrices(joint)
    product = matrices(old.fit.path(k, old.fit.PRODUCT))
    files = {}
    for arm in ORDER:
        edited = matrices(fit.path(k, fit.CENTER if arm == REVERSE else arm))
        new = combine(product, original, edited, arm == REVERSE)
        save_adapter(gg, path(k, arm), new, len(new))
        files[arm] = checksum(path(k, arm))
    c.save(done(k), cfg(k), files, lambda f: checked(k, f))
    print("Verified separate feed-forward and value factors", k, flush=True)


def setup(k, arm):
    ref = before(k)
    config, files = source.experiment().setup(ref)
    if arm == ref:
        return config, files
    data = fit.verified(k)
    model = files[0]
    if (
        config["parameters"] + fit.PARAMS != data["parameters"]
        or model.stat().st_size + path(k, arm).stat().st_size != data["bytes"]
        or model != old.fit.model(k)
        or files[1] != old.fit.path(k, old.fit.PRODUCT)
    ):
        raise ValueError("Wrong product base")
    config.update(
        arm=arm,
        owner=ref if arm == fit.ZERO else arm,
        parameters=data["parameters"],
        bytes=data["bytes"],
        adapter=checked(k)[arm],
        composition=read(done(k))["digest"],
    )
    return config, (model, path(k, arm))


@cache
def stage(k):
    work = trial.base.pack.parts.fresh.clone(trial.base.baseline.runner)
    work.cases = trial.panel.cases
    work.ORDER = (before(k), *ORDER)
    work.marker = lambda arm: marker(k, arm)
    work.setup = lambda arm: setup(k, arm)
    return work


def passed(original, scores):
    v = scores[fit.CENTER]
    return (
        len(v["solved"]) >= 12 + len(original["solved"])
        and len(v["conflict"]) >= 8 + len(original["conflict"])
        and not original["solved"] - v["solved"]
        and all(
            len(v["solved"]) > len(scores[m]["solved"]) for m in (fit.SHAM, REVERSE)
        )
    )


def report():
    rows = []
    timing = []
    verdicts = []
    for k in lesson.layout.FILES:
        if not any(marker(k, m).is_file() for m in ORDER):
            continue
        ref = before(k)
        teacher = source.experiment().checked(trial.TEACHER)[2]
        scores = {}
        for name in (ref, *ORDER):
            if not marker(k, name).is_file():
                continue
            config, data, hits = stage(k).checked(name)
            scores[name] = v = hits["first"]
            orig = scores[ref]
            rows.append(
                row(
                    k,
                    name,
                    *(
                        len(v[q])
                        for q in (
                            "valid",
                            "correct",
                            "cited",
                            "solved",
                            "conflict",
                            "agreement",
                        )
                    ),
                    len(v["solved"] - orig["solved"]),
                    len(orig["solved"] - v["solved"]),
                    *(len(teacher[b]["solved"] - v["solved"]) for b in ("24", "768")),
                )
            )
            timing.extend(trial.costs(k + "/" + name, config, data))
        if all(m in scores for m in ORDER):
            verdict = "passed" if passed(scores[ref], scores) else "failed"
            verdicts.append(f"{k} {verdict} the single-file test.")
    if not rows:
        return []
    return [
        START
        + " [Use one adapter for both computations](ACTIVATIONS.md#can-the-earlier-verdict-and-the-newer-citations-coexist-in-one-file). Each row covers 384 replies. Gained and Lost compare with the product trained from the 120B teacher. Missed counts teacher successes. Conflict and Equal require both complete replies.",
        "",
        "| Layout | File | Valid | Correct | Cited | Solved | Conflict | Equal | Gained | Lost | Missed 24 | Missed 768 |",
        "|---|---|" + "---:|" * 10,
        *rows,
        "",
        " ".join(["Each timing includes 768 prompts per order.", *verdicts]),
        "",
        "| File | Order | Parameters | Bytes | Buffers MiB | Tokens | Seconds |",
        "|---|---|" + "---:|" * 5,
        *timing,
        "",
    ]


def jobs():
    from campaign import Work

    for k in lesson.layout.FILES:
        yield Work(
            "value-product-" + k,
            done(k),
            (
                "flock",
                ".local/action-fit.lock",
                "./run-block-cut",
                "--value-product",
                k,
            ),
            (
                fit.done(k),
                old.fit.marker(k),
                marker(k, before(k)),
                trial.marker(k, fit.CENTER),
            ),
        )
    for arm in ORDER:
        for k in lesson.layout.FILES:
            needs = [
                done(k),
                marker(k, trial.TEACHER),
                trial.base.baseline.runner.e.BUILD,
            ]
            if arm != fit.ZERO:
                needs.append(marker(k, fit.ZERO))
            yield Work(
                "value-product-" + k + "-" + arm,
                marker(k, arm),
                (*lesson.cap.d.CMD[:-1], "dense_value_product.py", k, arm),
                tuple(needs),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) == 2:
            prepare(sys.argv[1])
        else:
            stage(sys.argv[1]).run(sys.argv[2])
