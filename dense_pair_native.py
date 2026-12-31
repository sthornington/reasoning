"""Score the two verdicts under read-back-verified gate interventions."""

from pathlib import Path

import dense_action_parent as parent
import dense_clutter_capture as cap
import dense_rebalance_native as native
from binding_portable import checksum

ROOT = native.ROOT / "paired"
SCRIPT = "dense_pair_native.py"
runner = parent.isolated(native)
runner.ROOT = ROOT
runner.SRC, runner.EXE, runner.BUILD = (
    ROOT / "paired.cpp",
    ROOT / "paired",
    ROOT / "build.json",
)


def source():
    text = native.source()
    yes, no = cap.cases.n.YES, cap.cases.n.NO
    replacements = [
        ("(mask==0)==original", "(!original || mask==0)"),
        (
            "<<std::max(0.,kl);",
            f"<<std::max(0.,kl)<<' '<<(double(out[{yes}])-double(out[{no}]));",
        ),
    ]
    for a, b in replacements:
        if text.count(a) != 1:
            raise ValueError("Changed measurement code")
        text = text.replace(a, b)
    return text


def spec():
    return {
        **native.spec(),
        "driver": checksum(Path(__file__)),
        "instrument": native.digest(source()),
    }


runner.source, runner.spec = source, spec


def job():
    from campaign import Work

    return Work(
        "pair-margin-build", runner.BUILD, ("python3", SCRIPT), (native.e.BUILD,)
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        runner.build()
