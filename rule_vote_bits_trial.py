"""Score the fixed-width compression experiment against its immediate parent."""

import sys

import rule_vote_bits as v
import rule_vote_blind as b
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read


def marker(k):
    if k not in (*v.ARMS, v.reset):
        raise ValueError("Unknown packed participant")
    return v.ROOT / (k + "-balanced.json")


def cfg(k):
    marker(k)
    base = b.cfg(v.PARENT, "direct")
    if k != v.reset:
        rec = v.records()["files"][k]
        base.update(model=rec["model"], adapter=rec["sha256"])
    return {**base, "arm": k, "precision": read(v.DONE)["digest"]}


def checked(k, file=None):
    doc = read(file or marker(k))
    data = doc["data"]
    if (
        doc["config"] != cfg(k)
        or digest(data) != doc["digest"]
        or not 0 < data["seconds"] < float("inf")
    ):
        raise ValueError("Different generation")
    b.fin.station.validate_buffers(data["buffers"])
    if k == v.reset:
        b.checked(v.PARENT)
        if data["replies"] != read(b.marker(v.PARENT))["data"]["replies"]:
            raise ValueError("Changed restored replies")
    return b.metrics(data["replies"], "direct")


def run(k):
    config = cfg(k)
    files = b.files(v.s, v.PARENT) if k == v.reset else (v.model(k), v.path(k))
    data = b.fin.student(config, marker(k), b.cases(), files)
    tmp = marker(k).with_suffix(".pending")
    write(tmp, {"config": config, "data": data, "digest": digest(data)})
    hits, groups = checked(k, tmp)
    tmp.replace(marker(k))
    print("Packed", k, len(hits), len(groups), flush=True)


def job(k):
    from campaign import Work

    deps = [v.DONE, b.marker(v.PARENT)]
    if k == v.reset:
        deps.extend(marker(a) for a in v.ARMS)
    return Work(
        "vote-precision-" + k,
        marker(k),
        (*b.t.d.pos.job().command[:-1], "rule_vote_bits_trial.py", k),
        tuple(deps),
    )


def early_jobs():
    import rule_anchor_trial as a
    from campaign import Work

    yield Work(
        "vote-precision-export",
        v.DONE,
        ("./torch-run", "rule_vote_bits.py"),
        (v.s.DONE, b.marker(v.PARENT)),
    )
    for k in (*v.ARMS, v.reset):
        yield job(k)
    for k in (*v.ARMS, v.reset):
        yield a.job(k, "direct")


def extra_jobs():
    import rule_anchor_trial as a

    for k in (*v.ARMS, v.reset):
        yield a.job(k, "year")
    for panel in ("fresh", "locked"):
        for k in v.ARMS:
            yield a.job(k, panel)


def report():
    if not v.DONE.is_file():
        return []
    data = v.records()
    prior = v.s.records()["files"][v.PARENT]
    plans = data["plans"]
    lines = [
        "### Can the wider model fit in the smaller file?",
        "",
        "All four [precision plans](ACTIVATIONS.md#can-fewer-bits-preserve-the-wider-model) keep every channel and the same adapter. Guided and Shuffle also lower the precision of the tied vocabulary. FFN only and Table only isolate the two changes. The errors below sum squared residual changes divided by squared signal size at each feed-forward layer. The four columns measure answered and pending questions, then the difference between two measurements or two comparison directions. They exclude vocabulary changes and compounding across layers.",
        "",
        "| Plan | Split | Answered | Pending | Measurement | Wording | Sum |",
        "|---|---|---:|---:|---:|---:|---:|",
        *(
            row(k, fold, *(f"{a:.6f}" for a in (*plans[k][fold], sum(plans[k][fold]))))
            for fold in ("fit", "check")
            for k in (v.GUIDED, v.SHUFFLE)
        ),
        "",
        "| File | Stored parameters | Bytes with adapter | Saved | FFN matrices changed | Vocabulary changed |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for k, info in [(v.PARENT, prior), *data["files"].items()]:
        keys = plans[k]["keys"] if k != v.PARENT else {}
        lines.append(
            row(
                k,
                f"{info['parameters']:,}",
                f"{info['bytes']:,}",
                f"{1 - info['bytes'] / prior['bytes']:.2%}",
                len(keys) - (v.VOCAB in keys),
                "Yes" if v.VOCAB in keys else "No",
            )
        )
    lines.append("")
    done = [k for k in (*v.ARMS, v.reset) if marker(k).exists()]
    if not done:
        return lines
    parent = b.checked(v.PARENT)
    teachers = [
        b.checked(b.TEACHER, mode)[0] if b.marker(b.TEACHER, mode).is_file() else None
        for mode in b.fin.MODES
    ]
    lines.extend(
        [
            "We reused the balanced panel for diagnosis. Losses count previously correct complete replies from the edited 1.62 GB parent. Teacher misses count the teacher’s correct replies that the student lost at each teacher budget. MiB covers reported buffers and seconds cover batch generation.",
            "",
            "| File | Complete /864 | Gained | Lost | Groups /72 | Missed at 24 | Missed at 768 | MiB | Seconds |",
            "|---|" + "---:|" * 8,
        ]
    )
    for k in (v.PARENT, *done):
        hits, groups = parent if k == v.PARENT else checked(k)
        obs = read(b.marker(k) if k == v.PARENT else marker(k))["data"]
        lines.append(
            row(
                k,
                len(hits),
                len(hits - parent[0]),
                len(parent[0] - hits),
                len(groups),
                *(len(t - hits) if t is not None else "—" for t in teachers),
                f"{sum(obs['buffers'].values()):,.2f}",
                f"{obs['seconds']:.1f}",
            )
        )
    return [*lines, ""]


if __name__ == "__main__":
    run(sys.argv[1])
