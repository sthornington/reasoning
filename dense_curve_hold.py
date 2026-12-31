"""Causal test of three frozen 32-channel sets without modifying the weights."""

import sys
from pathlib import Path

import dense_curve_rank as rank
from binding_portable import checksum
from width_study import read

parts = rank.p
prior = parts.earlier
PEAK = parts.PEAK
RULES = (
    "unchanged",
    *(a + " " + b for b in ("zero", "double") for a in ("ordinary", *rank.RULES)),
)
SOURCE = Path("dense_curve_hold.cpp")


def folder(panel):
    return parts.folder(panel) / "hold"


def marker(panel):
    return folder(panel) / "results.json"


def setup(panel, build=False):
    module = parts.fresh.clone(prior)
    module.folder = lambda p, k: folder(p)
    module.SOURCE = SOURCE
    calc, files, cfg = module.setup(panel, parts.ARM, build)

    def verify(rows, n):
        if n != parts.N * 5:
            raise ValueError("Different original capture")
        return prior.trial.tap.verify(rows, parts.N * len(RULES))

    calc.verify = verify
    return (
        calc,
        files,
        {
            "code": checksum(Path(__file__)),
            "panel": panel,
            "selection": read(rank.marker(panel))["digest"],
            "setup": cfg,
            "replay": read(prior.marker(panel, parts.ARM))["digest"],
        },
    )


def validate(rows, baseline, n):
    prior.trial.tap.verify(rows, n * len(RULES))
    outputs = {k: rows[i :: len(RULES)] for i, k in enumerate(RULES)}
    if outputs["unchanged"] != baseline["unchanged"] or any(
        outputs["ordinary " + k] != baseline[k] for k in ("zero", "double")
    ):
        raise ValueError("Changed original intervention")
    return outputs


def checked(panel, path=None):
    rank.checked(panel)
    data = parts.c.load(path or marker(panel), setup(panel)[2])
    return validate(data["rows"], prior.checked(panel, parts.ARM), parts.N)


def run(panel):
    dest = marker(panel)
    if dest.is_file():
        return checked(panel)
    calc, files, cfg = setup(panel, True)
    choices = rank.checked(panel)["choices"]
    ids = dest.with_suffix(".groups")
    ids.write_text("".join(" ".join(map(str, choices[k])) + "\n" for k in rank.RULES))
    replay = dest.with_suffix(".check")
    rows = calc.forward(PEAK, files, replay, dest.with_suffix(".log"), (ids, 25, 24))
    if replay.read_text() != f"verified {parts.N} restorations\n":
        raise ValueError("Missing restorations")
    parts.c.save(dest, cfg, {"rows": rows}, lambda p: checked(panel, p))
    print("Verified three channel interventions and recovery", panel, flush=True)


def job(panel):
    from campaign import Work

    return Work(
        "curve-hold-" + panel,
        marker(panel),
        (*prior.trial.tap.cap.d.CMD[:-1], "dense_curve_hold.py", panel),
        (rank.marker(panel), prior.marker(panel, parts.ARM)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(sys.argv[1])
