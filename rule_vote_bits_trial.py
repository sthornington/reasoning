"""Score the fixed-width compression experiment against its immediate parent."""

import sys

import rule_vote_bits as v
import rule_vote_blind as b
import rule_vote_recode as inside
import rule_vote_round as r
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read


def study(k):
    for m in (v, r, inside):
        if k in (*m.ARMS, m.reset):
            return m
    raise ValueError("Unknown packed participant")


def marker(k):
    return study(k).ROOT / (k + "-balanced.json")


def parent(k):
    m = study(k)
    return b.marker(v.PARENT) if m is v else marker(m.PARENT)


def cfg(k):
    m = study(k)
    base = b.cfg(v.PARENT, "direct")
    if k != v.reset:
        rec = (
            v.records()["files"][m.PARENT] if k == m.reset else m.records()["files"][k]
        )
        base.update(model=rec["model"], adapter=rec["sha256"])
    return {**base, "arm": k, "precision": read(m.DONE)["digest"]}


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
    m = study(k)
    if k == m.reset:
        (b.checked if m is v else checked)(m.PARENT)
        if data["replies"] != read(parent(k))["data"]["replies"]:
            raise ValueError("Changed restored replies")
    return b.metrics(data["replies"], "direct")


def files(k):
    m = study(k)
    if k == v.reset:
        return b.files(v.s, v.PARENT)
    if k == m.reset:
        return files(m.PARENT)
    return m.model(k), m.path(k)


def run(k):
    config = cfg(k)
    data = b.fin.student(config, marker(k), b.cases(), files(k))
    tmp = marker(k).with_suffix(".pending")
    write(tmp, {"config": config, "data": data, "digest": digest(data)})
    hits, groups = checked(k, tmp)
    tmp.replace(marker(k))
    print("Packed", k, len(hits), len(groups), flush=True)


def job(k):
    from campaign import Work

    m = study(k)
    deps = [m.DONE, parent(k)]
    if k == m.reset:
        deps.extend(marker(a) for a in m.ARMS)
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
    yield Work(
        "vote-round-export", r.DONE, ("./torch-run", "rule_vote_round.py"), (v.DONE,)
    )
    yield Work(
        "vote-inside-export",
        inside.DONE,
        ("./torch-run", "rule_vote_recode.py"),
        (r.DONE,),
    )
    for m in (v, r, inside):
        for k in (*m.ARMS, m.reset):
            yield job(k)
    for m in (v, r, inside):
        for k in (*m.ARMS, m.reset):
            yield a.job(k, "direct")


def extra_jobs():
    import rule_anchor_trial as a

    for m in (v, r, inside):
        for k in (*m.ARMS, m.reset):
            yield a.job(k, "year")
    for panel in ("fresh", "locked"):
        for m in (v, r, inside):
            for k in m.ARMS:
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
    done = [k for m in (v, r, inside) for k in (*m.ARMS, m.reset) if marker(k).exists()]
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
    if any(study(k) in (r, inside) for k in done):
        guided = checked(r.PARENT)[0]
        lines.extend(
            [
                "",
                "The following paired counts isolate the additional code changes relative to the uncorrected guided 1.38 GB file.",
                "",
                "| File | Gained | Lost | Original retained |",
                "|---|---:|---:|---:|",
            ]
        )
        for k in done:
            if study(k) in (r, inside):
                now = checked(k)[0]
                lines.append(
                    row(k, len(now - guided), len(guided - now), len(now & guided))
                )
    return [*lines, ""]


if __name__ == "__main__":
    run(sys.argv[1])
