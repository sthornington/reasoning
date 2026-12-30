"""Change the work allowance on the same balanced cases and physical participants."""

import sys
from collections import Counter

import rule_vote_scope as s
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

b, v, r, t = s.b, s.v, s.r, s.t
MODE = "deliberating"
ORDER = (
    v.PARENT,
    s.ORIGINAL,
    v.GUIDED,
    *r.ARMS,
    v.reset,
    *t.inside.ARMS,
    t.inside.reset,
)
RESTORE = {v.reset: v.PARENT, t.inside.reset: v.GUIDED}
ROOT = v.ROOT / "allowance"


def marker(k):
    if k not in ORDER:
        raise ValueError("Unknown participant")
    return ROOT / (k + ".json")


def direct(k):
    return b.marker(k) if k in (s.ORIGINAL, v.PARENT) else t.marker(k)


def config(k):
    marker(k)
    short = read(direct(k))["config"]
    base = b.fin.config("parent", MODE)
    if (
        short["cases"] != b.PIN
        or short["mode"] != "direct"
        or short["runtime"] != base["runtime"]
    ):
        raise ValueError("Unmatched reference")
    base.pop("tokens")
    return {
        **base,
        "arm": k,
        "model": short["model"],
        "adapter": short["adapter"],
        "cases": b.PIN,
        "study": "balanced",
        "teacher": read(b.marker(b.TEACHER, MODE))["digest"],
        "prior": read(direct(k))["digest"],
    }


def checked(k, file=None):
    doc = read(file or marker(k))
    data = doc["data"]
    if (
        doc["config"] != config(k)
        or doc["digest"] != digest(data)
        or not 0 < data["seconds"] < float("inf")
    ):
        raise ValueError("Changed replies")
    b.fin.station.validate_buffers(data["buffers"])
    before = (b.checked if k in (s.ORIGINAL, v.PARENT) else t.checked)(k)[0]
    if k in RESTORE:
        checked(RESTORE[k])
        if data["replies"] != read(marker(RESTORE[k]))["data"]["replies"]:
            raise ValueError("Restored replies differ")
    now, groups = b.metrics(data["replies"], MODE)
    errors = Counter(
        b.fin.grade(ans, g, b.fin.BUDGET[MODE])
        for ans, (_, g) in zip(data["replies"], b.cases(), strict=True)
    )
    return now, groups, before, errors, data["seconds"], sum(data["buffers"].values())


def run(k):
    ROOT.mkdir(exist_ok=True, parents=True)
    b.checked(b.TEACHER, MODE)
    cfg = config(k)
    data = b.fin.student(cfg, marker(k), b.cases(), s.files(k))
    tmp = marker(k).with_suffix(".pending")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    now, groups, before, errors, *_ = checked(k, tmp)
    tmp.replace(marker(k))
    print(
        "At 768",
        k,
        len(now),
        len(groups),
        len(now - before),
        len(before - now),
        errors,
        flush=True,
    )


def job(k):
    from campaign import Work

    deps = [b.marker(b.TEACHER, MODE), direct(k)]
    if k in RESTORE:
        deps.extend(marker(a) for a in ORDER[: ORDER.index(k)])
    return Work(
        "vote-allowance-" + k,
        marker(k),
        (*b.t.d.pos.job().command[:-1], "rule_vote_allowance.py", k),
        tuple(deps),
    )


def jobs():
    for k in s.LONG[:5]:
        yield s.job(k, MODE)
    yield job(v.PARENT)
    yield job(s.ORIGINAL)
    for k in s.LONG[5:]:
        yield s.job(k, MODE)


def extra_jobs():
    for k in ORDER[2:]:
        yield job(k)


def report():
    done = [k for k in ORDER if marker(k).is_file()]
    if not done:
        return []
    teacher = b.checked(b.TEACHER, MODE)[0]
    rows = []
    for k in done:
        now, groups, before, errors, seconds, buf = checked(k)
        rows.append(
            row(
                k,
                len(before),
                len(now),
                len(now - before),
                len(before - now),
                len(groups),
                len(teacher - now),
                *(errors[key] for key in ("decision", "citation", "format", "cutoff")),
                f"{seconds:.1f}",
                f"{buf:,.2f}",
            )
        )
    return [
        "### Does the student benefit from deliberation on the balanced comparisons?",
        "",
        f"The teacher completed {len(teacher)} of 864 comparisons with the extended allowance. The student sees the same 864 questions under both budgets. The longer condition adds the existing deliberation instruction as well as increasing the limit. Gains and losses compare the same physical file at 24 and 768 tokens. Groups require all twelve replies for a subject and station. Time covers generation at the longer budget. MiB sums reported buffers.",
        "",
        "| File | At 24 | At 768 | Gained | Lost | Groups /72 | Teacher missed | Verdict errors | Citation errors | Format errors | Cutoffs | Seconds | MiB |",
        "|---|" + "---:|" * 12,
        *rows,
        "",
    ]


if __name__ == "__main__":
    run(sys.argv[1])
