"""Paired immediate responses from the frozen sixth-panel deployments."""

import sys

import rule_sixth as sixth
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

r = sixth.r


def marker(k):
    if k not in sixth.STATIC:
        raise ValueError("Recovery requires a standalone deployment")
    return sixth.ROOT / "immediate" / (k + ".json")


def job(k):
    from campaign import Work

    out = marker(k)
    full = sixth.job(k)
    return Work(
        "rule-recovery-" + k,
        out,
        (*full.command[:-2], "rule_recovery.py", k),
        (*full.requires, full.marker),
    )


def config(k, study):
    marker(k)
    cfg, long = sixth.config(k, study)
    groups = sixth.prior.ordered_examples(
        sixth.verified(read(sixth.INPUTS)), sixth.questions(), 24
    )
    for (seq, answer), (direct, label) in zip(long, groups["extended"], strict=True):
        if direct != seq + sixth.prior.d.reserve.END or answer != label:
            raise ValueError("Different prefix or answer")
    return {**cfg, "budget": 24, "prompts": digest(groups)}, groups


def checked(k, study):
    doc = read(marker(k))
    cfg, groups = config(k, study)
    if doc["config"] != cfg or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed immediate responses")
    r.test.validate(k, "direct", doc["data"], groups)
    return doc["data"]


def run(k):
    out = marker(k)
    with r.trial.mix.source_snapshot():
        study = sixth.study.checked()
        sixth.checked(k, study_data=study)
        cfg, groups = config(k, study)
        path = sixth.STATIC[k]
        if checksum(path) != cfg["model"]:
            raise ValueError("Different weights before immediate trial")
        out.parent.mkdir(parents=True, exist_ok=True)
        data = r.test.trial.direct(
            path, cfg, groups, out.with_suffix(".log"), runner=r.test.build(True)
        )
        r.test.validate(k, "direct", data, groups)
        if checksum(path) != cfg["model"] or config(k, study)[0] != cfg:
            raise ValueError("Deployment changed during immediate trial")
        write(out, {"config": cfg, "data": data, "digest": digest(data)})
        checked(k, study)
        print(k, "immediate responses verified")


if __name__ == "__main__":
    run(sys.argv[1])
