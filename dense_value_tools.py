"""Measure whether changing attention preserves autonomous actions and reading."""

import sys
from functools import cache
from pathlib import Path

import dense_request_report as metrics
import dense_value_files as files
from binding_portable import checksum
from followups import row
from width_study import read

product = files.product
t = product.old.t
PANEL = t.TRANSFER
NEW = (files.CENTER, files.COMBINED)
PARENTS = {files.CENTER: files.JOINT, files.COMBINED: files.PRODUCT}
START = "**Did the value edit preserve independent searches and reading?**"


def baseline(k, arm):
    study = product.old.stage(k)
    if arm == files.JOINT:
        return study.action
    if arm == files.PRODUCT:
        return study
    raise ValueError("No prior transfer run")


def marker(k, arm, panel=PANEL):
    if k not in files.COMPACT or panel != PANEL:
        raise ValueError("Wrong panel or layout")
    if arm in NEW:
        return files.lesson.root(k) / ("tools-" + arm + ".json")
    return baseline(k, arm).marker(k, arm, panel)


def setup(k, arm, panel=PANEL):
    marker(k, arm, panel)
    parent = PARENTS[arm]
    cfg, paths = baseline(k, parent).layout(k, parent, panel)
    info, loaded = files.layout(k, arm)
    if (
        paths[0] != loaded[0]
        or cfg["model"] != info["model"]
        or cfg["parameters"] + files.trial.fit.PARAMS != info["parameters"]
    ):
        raise ValueError("Unexpected architecture change")
    cfg.update(
        value_edit=checksum(Path(__file__)),
        files=checksum(Path(files.__file__)),
        prior_transfer=read(marker(k, parent))["digest"],
        source_response=read(files.prior(k, arm))["digest"],
        rule=arm,
        file=f"values-{k}-{arm}",
        **info,
    )
    return cfg, loaded


def checked(k, arm, panel=PANEL, path=None):
    if arm not in NEW:
        cfg, data, hits = baseline(k, arm).checked(k, arm, panel)
        original = read(files.prior(k, arm))["config"]
        if any(cfg[a] != original[a] for a in files.FIELDS):
            raise ValueError("Different task weights")
        return cfg, data, hits
    cfg, _ = setup(k, arm, panel)
    data = files.c.load(path or marker(k, arm, panel), cfg)
    return cfg, data, t.validate(cfg, data)


@cache
def runner():
    work = files.lesson.cap.parent.isolated(metrics.trial.action)
    work.marker, work.layout, work.checked = marker, setup, checked
    return work


def changes(now, old, teacher):
    return [
        len(now),
        len(now - old),
        len(old - now),
        len(teacher),
        len(teacher - now),
        len(now - teacher),
    ]


def report():
    if not any(marker(k, a).exists() for k in files.COMPACT for a in NEW):
        return []
    refs = {
        int(budget): score for budget, score in metrics.contrast.teachers(PANEL).items()
    }
    rows = []
    calls = []
    decisions = []
    for k in files.COMPACT:
        seen = {}
        for arm in (files.JOINT, files.PRODUCT, *NEW):
            if not marker(k, arm).exists():
                continue
            _, data, hit = checked(k, arm)
            now = metrics.scores(PANEL, hit)
            seen[arm] = now
            before = seen[PARENTS.get(arm, files.JOINT)]
            if set(now) != set(refs[768]) or set(now) != set(refs[24]):
                raise ValueError("Teacher panel changed")
            calls.append(
                row(
                    k,
                    arm,
                    *metrics.calls(data["catalog"]),
                    *metrics.sequence(data["catalog"]),
                )
            )
            for skill, (success, groups) in now.items():
                gold = refs[768][skill][0]
                rows.append(
                    row(
                        k,
                        arm,
                        skill,
                        *changes(success, before[skill][0], gold),
                        len(refs[24][skill][0] - success),
                        len(groups),
                        len(refs[768][skill][1] - groups),
                    )
                )
            if arm == files.COMBINED:
                passed = all(
                    not (before[q][0] | refs[768][q][0]) - now[q][0] for q in now
                ) and all(
                    len(now[q][0]) > len(before[q][0]) for q in ("search", "reading")
                )
                decisions.append(k + " " + ("passed." if passed else "failed."))
    return [
        START
        + " [Fixed simulated evidence environment](ACTIVATIONS.md#do-the-improved-citations-preserve-tool-use-and-broad-reasoning). Search scores 192 autonomous episodes, reading 48 supplied-record controls, cold 240 temperature judgments and month 384 date decisions. Gains and losses compare combined with product and the other files with Joint. Teacher, Missed, Extra and Missed groups use the longer budget. Short misses uses the 24-token teacher.",
        "",
        "| Layout | Fit | Skill | Solved | Gained | Lost | Teacher | Missed | Extra | Short misses | Groups | Missed groups |",
        "|---|---|---|" + "---:|" * 9,
        *rows,
        "",
        " ".join(
            [
                "The first three counts cover correct database and web starts and needless calls. The remaining counts cover 96 cases needing both tools. After a correct database start the model can request the right month, repeat the database, request another month or stop. The last outcome also includes invalid actions.",
                *decisions,
            ]
        ),
        "",
        "| Layout | Fit | Database | Web | Extra | Database first | Both | Repeat | Wrong month | Other |",
        "|---|---|" + "---:|" * 8,
        *calls,
        "",
    ]


def jobs():
    from campaign import Work

    for arm in NEW:
        for k in files.COMPACT:
            yield Work(
                "value-tools-" + k + "-" + arm,
                marker(k, arm),
                (*t.d.CMD[:-1], "dense_value_tools.py", k, arm),
                (files.prior(k, arm), marker(k, PARENTS[arm]), t.e.BUILD),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        key, arm = sys.argv[1:]
        checked(key, PARENTS[arm])
        runner().run(key, arm, PANEL)
