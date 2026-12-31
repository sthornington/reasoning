"""Distinguish loss of the verdict from loss of the remaining answer after a cut."""

import sys
from functools import cache
from pathlib import Path

import dense_action_split as split
import dense_curve_trial as source
from binding_portable import checksum
from followups import row
from width_study import read

fit = split.joint
pack, c = source.pack, source.pack.parts.c
K = pack.SMALL
ROOT = pack.ROOT / "refit"
DONE = ROOT / "factor-check.json"
ORIG = pack.STANDARD
FULL, WORD, REST, SHAM, SEPARATE, RESET = ORDER = (
    "full",
    "verdict",
    "rest",
    "shuffle",
    "separate",
    "replay",
)
START = "**Which part of the answer needs a new fit on the smaller network?**"


def marker(name):
    if name in (ORIG, source.TEACHER, source.PARENT):
        return source.marker(name)
    if name not in ORDER:
        raise ValueError("Unexpected refit")
    return ROOT / (name + ".json")


def path(name):
    if name in (ORIG, RESET):
        return pack.files(ORIG)[1]
    if name in (WORD, REST):
        return ROOT / (name + ".gguf")
    if name == SEPARATE:
        return split.path(K, split.SPLIT)
    return fit.path(K, {FULL: fit.JOINT, SHAM: fit.SHUFFLE}[name])


def cfg():
    return {
        "study": checksum(Path(__file__)),
        "original": read(pack.DONE)["digest"],
        "fit": read(fit.marker(K))["digest"],
        "other": read(split.marker(K))["digest"],
        "writer": checksum(Path("rule_vote_rank.py")),
    }


def splice(before, after, span):
    import numpy as np

    a, z = fit.prior.A, fit.prior.B

    def same(x, y):
        return x.shape == y.shape and x.dtype == y.dtype and np.array_equal(x, y)

    if set(before) != set(after) or any(
        not same(before[k], after[k]) for k in before if k not in (a, z)
    ):
        raise ValueError("Earlier adapter factors changed")
    out = before.copy()
    for key in (a, z):
        left = before[key] if key == a else before[key].T
        right = after[key] if key == a else after[key].T
        if (
            left.shape != right.shape
            or left.shape[0] != 32
            or not same(left[:4], right[:4])
            or np.any(left[19:])
            or np.any(right[19:])
        ):
            raise ValueError("Not comparable rank directions")
        updated = left.copy()
        updated[span] = right[span]
        out[key] = np.ascontiguousarray(updated if key == a else updated.T)
    return out


def verified(file=DONE):
    record = c.load(file, cfg())
    standard, _ = pack.verify(ORIG)
    if (
        set(record) != {ORIG, *ORDER[:-1]}
        or record[ORIG] != standard["adapter"]
        or any(
            checksum(path(k)) != sha
            or path(k).stat().st_size != path(ORIG).stat().st_size
            for k, sha in record.items()
        )
    ):
        raise ValueError("Changed refit")
    return record


def prepare():
    import bit_tensors
    from rule_vote_rank import save_adapter

    if DONE.exists():
        return verified()
    ROOT.mkdir(exist_ok=True, parents=True)
    old, _ = pack.verify(ORIG)
    joint = fit.checked(K)["edits"]
    alternative = split.checked(K)["edits"][split.SPLIT]
    for rec in (joint[fit.JOINT], joint[fit.SHUFFLE], alternative):
        if any(rec[q] != old[q] for q in ("model", "parameters", "bytes")):
            raise ValueError("Changed base")
    big = fit.ac.checked(pack.LARGE)
    small = fit.ac.checked(K)
    if (
        big["tokens"] != small["tokens"]
        or [x[:4] for x in big["records"]] != [x[:4] for x in small["records"]]
        or read(fit.ac.marker(K))["config"]["inputs"]
        != read(fit.ac.marker(pack.LARGE))["config"]["inputs"]
    ):
        raise ValueError("Wrong training histories")
    gg = bit_tensors.library()

    def matrices(name):
        return {t.name: t.data for t in gg.GGUFReader(str(path(name))).tensors}

    base, native = matrices(ORIG), matrices(FULL)
    for arm, span in [(WORD, slice(4, 6)), (REST, slice(6, 19))]:
        combined = splice(base, native, span)
        save_adapter(gg, path(arm), combined, len(combined))
    rebuilt = splice(matrices(WORD), matrices(REST), slice(6, 19))
    if any(rebuilt[k].tobytes() != v.tobytes() for k, v in native.items()):
        raise ValueError("Complementary edits do not restore the new fit")
    result = {k: checksum(path(k)) for k in (ORIG, *ORDER[:-1])}
    c.save(DONE, cfg(), result, verified)
    print(
        "Verified matched trajectories and two complementary edits",
        len(set(result.values())),
        flush=True,
    )


def setup(name):
    base, files = source.setup(ORIG)
    if name == ORIG:
        return base, files
    if name not in ORDER:
        raise ValueError("Unregistered arm")
    key = ORIG if name == RESET else name
    sha = verified()[key]
    return {**base, "refit": cfg(), "arm": name, "owner": key, "adapter": sha}, (
        files[0],
        path(name),
    )


@cache
def stage():
    worker = pack.parts.fresh.clone(source.runner)
    worker.ORDER = (ORIG, *ORDER)
    worker.cases = source.panel.cases
    worker.setup = setup
    worker.marker = marker
    return worker


def checked(name):
    if name in (ORIG, source.PARENT, source.TEACHER):
        return source.checked(name)
    return stage().checked(name)


def passes(arms):
    valid = {k: len(x["valid"]) for k, x in arms.items()}
    interaction = valid[FULL] - valid[WORD] - valid[REST] + valid[ORIG]
    decision = all(
        len(arms[FULL][q]) > len(arms[k][q])
        for q in ("solved", "conflict")
        for k in (SHAM, ORIG)
    )
    keep = not (arms[source.PARENT]["solved"] - arms[FULL]["solved"])
    return valid[WORD] > valid[REST], interaction, decision, keep


def report():
    if not marker(FULL).is_file():
        return []
    hits = {}
    rows = []
    costs = []
    for name in (source.TEACHER, source.PARENT, ORIG, *ORDER):
        if not marker(name).is_file():
            continue
        config, record, scores = checked(name)
        if name == source.TEACHER:
            hits.update(scores)
            continue
        hits[name] = v = scores["first"]
        done = v["solved"]
        rows.append(
            row(
                name,
                *(
                    len(v[k])
                    for k in (
                        "valid",
                        "correct",
                        "cited",
                        "solved",
                        "conflict",
                        "groups",
                    )
                ),
                *(len(hits[k]["solved"] - done) for k in (source.PARENT, "24", "768")),
            )
        )
        costs.extend(source_cost(name, config, record))
    status = "Comparison pending."
    if RESET in hits:
        first, interaction, decision, keep = passes(hits)
        status = " ".join(
            [
                "Verdict yielded more valid submissions than Rest."
                if first
                else "Verdict failed to beat Rest on valid submissions.",
                f"The validity interaction was {interaction} replies (Full minus Verdict minus Rest plus Standard).",
                "Full beat both decision controls."
                if decision
                else "Full failed the decision test.",
                "Full retained every parent success."
                if keep
                else "Full lost parent successes.",
                "Standard replayed exactly.",
            ]
        )
    return [
        START
        + " [Refit matched factors at 2.20B](ACTIVATIONS.md#should-the-smaller-model-relearn-the-verdict-the-citation-or-both). Standard inherits all factors. Full refits the output directions on the smaller model’s own histories. Verdict and Rest replace only the indicated directions. Shuffle changes the teacher verdict targets. Separate targets submission and sign independently. All students answer directly. Count 384 replies, 96 conflict pairs and 12 stations. "
        + status,
        "",
        "| File | Valid | Correct | Cited | Solved | Conflict | Stations | Missed parent | Missed 24 | Missed 768 |",
        "|---|" + "---:|" * 9,
        *rows,
        "",
        "Time and token totals cover all 768 prompts per order. Buffers sum model, adapter, cache and compute allocations in MiB.",
        "",
        "| File | Order | Parameters | Bytes | Buffers MiB | Tokens | Seconds |",
        "|---|---|" + "---:|" * 5,
        *costs,
        "",
    ]


def source_cost(name, config, record):
    from dense_curve_pack_report import costs

    return costs(name, config, record)


def jobs():
    from campaign import Work

    yield Work(
        "curve-factor-check",
        DONE,
        ("flock", ".local/action-fit.lock", "./run-block-cut", "--curve-refit"),
        (fit.marker(K), split.marker(K), fit.ac.marker(pack.LARGE), pack.DONE),
    )
    for name in ORDER:
        needs = (marker(ORIG), source.runner.e.BUILD, DONE)
        if name == RESET:
            needs += tuple(marker(k) for k in ORDER[:-1])
        yield Work(
            "curve-refit-" + name,
            marker(name),
            (*source.panel.t.d.CMD[:-1], "dense_curve_refit.py", name),
            needs,
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) > 1:
            stage().run(sys.argv[1])
        else:
            prepare()
