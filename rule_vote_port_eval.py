"""Unassisted generations on identical station histories at both physical widths."""

import sys

import rule_vote_finish as fin
import rule_vote_port as port
import rule_vote_unseen as unseen
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

ROLES = (port.PARENT, *port.ARMS, port.reset)
PANELS = ("original", "independent")
ROOT = port.ROOT / "generations"


def marker(arm, panel):
    if arm not in ROLES or panel not in PANELS:
        raise ValueError("Unregistered panel or file")
    return ROOT / f"{arm}-{panel}.json"


def jobs(panel):
    from campaign import Work

    cmd = fin.t.job(port.PARENT, "direct").command[:-3]
    for arm in ROLES:
        deps = [port.DONE]
        if arm != port.PARENT:
            deps.append(marker(port.PARENT, panel))
        if arm == port.reset:
            deps.extend(marker(k, panel) for k in port.ARMS)
        if panel == "independent":
            deps.extend((unseen.marker("parent"), marker(arm, "original")))
        yield Work(
            "vote-compact-" + panel + "-" + arm,
            marker(arm, panel),
            (*cmd, "rule_vote_port_eval.py", arm, panel),
            tuple(deps),
        )


def trial(arm, panel):
    marker(arm, panel)
    module = fin if panel == "original" else unseen
    cfg = module.config("parent", "direct")
    if arm in (port.PARENT, port.reset):
        participant = port.PARENT
        study = port.small
        info = read(study.DONE)["data"]["files"][participant]
    else:
        participant = arm
        study = port
        info = study.records()["files"][participant]
    files = study.model(participant), study.path(participant)
    examples = module.cases()
    if digest(examples) != cfg["cases"]:
        raise ValueError("Unequal questions")
    return (
        {
            **cfg,
            "arm": arm,
            "panel": panel,
            "model": info["model"],
            "adapter": info["sha256"],
        },
        examples,
        files,
    )


def checked(arm, panel, path=None):
    doc = read(path or marker(arm, panel))
    cfg, examples, _ = trial(arm, panel)
    data = doc["data"]
    if (
        cfg != doc["config"]
        or doc["digest"] != digest(data)
        or not 0 < data["seconds"] < float("inf")
        or len(data["replies"]) != len(examples)
    ):
        raise ValueError("Invalid response run")
    fin.station.validate_buffers(data["buffers"])
    if arm == port.reset:
        original = checked(port.PARENT, panel)[1]["replies"]
        if data["replies"] != original:
            raise ValueError("Compact rollback changed")
    sets = (
        fin.summary(data, "direct")[0]
        if panel == "original"
        else unseen.summary(data, "direct")
    )
    return sets, data


def run(arm, panel):
    cfg, examples, files = trial(arm, panel)
    dest = marker(arm, panel)
    dest.parent.mkdir(parents=True, exist_ok=True)
    data = fin.student(cfg, dest, examples, files)
    tmp = dest.with_suffix(".pending")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    sets, _ = checked(arm, panel, tmp)
    tmp.replace(dest)
    print("Validated compact", arm, panel, {k: len(v) for k, v in sets.items()})


def report():
    if not port.DONE.exists():
        return []
    fit = port.records()
    first = fit["files"][port.ARMS[0]]
    lines = [
        "### Can the 1.38 GB student use the same correction?",
        "",
        f"Keep the eight examples, layer and gain fixed. Refit the input coefficient on the 6,144 inputs of the narrower down projection. The angle between the original and locally measured correction directions has cosine {fit['cosine']:.4f}. The two norms are {fit['norms'][0]:.3f} and {fit['norms'][1]:.3f}. Each compact deployment contains {first['parameters']:,} parameters and {first['bytes']:,} bytes, matching Compact High.",
        "",
        "Transfer and Reverse use the same direction with opposite signs. Weight uses the transferred direction with ordinary SVD. Local remeasures the correction in the narrower file on the same eight cases. All other variants retain the leading output directions on the calibration activations. The input projection, template and token budget are matched across compact variants. No donor prompt is supplied at inference.",
        "",
    ]
    for panel in PANELS:
        if not marker(port.PARENT, panel).exists():
            continue
        if panel == "original":
            wide = fin.checked("parent", "direct")[0][0]
            teacher = fin.checked("teacher", "deliberating")[0][0]
        else:
            wide = unseen.checked("parent")
            teacher = (
                unseen.checked("teacher", "deliberating")
                if unseen.marker("teacher", "deliberating").is_file()
                else None
            )
        old = checked(port.PARENT, panel)[0]
        compared = {}
        values = []
        resources = []
        for arm in ROLES:
            if not marker(arm, panel).is_file():
                continue
            result, data = checked(arm, panel)
            compared[arm] = result
            for tag, hits in result.items():
                ref = old[tag]
                pair = (
                    [len(hits & teacher[tag]), len(teacher[tag] - hits)]
                    if teacher
                    else ["–", "–"]
                )
                values.append(
                    row(
                        arm,
                        tag,
                        len(hits),
                        len(hits - ref),
                        len(ref - hits),
                        len(wide[tag]),
                        len(wide[tag] - hits),
                        *pair,
                    )
                )
            resources.append(
                row(
                    arm,
                    f"{data['seconds']:.2f}",
                    f"{sum(data['buffers'].values()):.2f}",
                )
            )
        if panel == "independent":
            lines += unseen.compact_rows(compared, port.PARENT)
        lines += [
            f"The {panel} panel has {432 if panel == 'original' else 864} complete answers from 24 records. Gains and losses compare against Compact High. Wide is the original 1.62 GB Low student. The last two columns compare with the deliberating teacher. A dash indicates a pending reference.",
            "",
            "| Adapter | Test | Right | Gained | Lost | Wide | Wide lost | Teacher kept | Teacher lost |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|",
            *values,
            "",
            "| Adapter | Seconds | Server buffers in MiB |",
            "|---|---:|---:|",
            *resources,
            "",
        ]
    return lines


if __name__ == "__main__":
    run(*sys.argv[1:])
