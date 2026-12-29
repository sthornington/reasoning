"""Report the protected clue term and whether joint changes preserve successes."""

import rule_clue_fit as fit
import rule_family_stats as groups
import rule_time_gate_report as common
from followups import row

r = fit.r


@r.trial.mix.source_snapshot()
def report():
    if not fit.DONE.exists():
        return []
    data = fit.checked()
    rows = []
    for k in ("project", *fit.METHODS):
        n, norm = data["changes"].get(k, [0, 0])
        rows.append(
            row(k, f"{n:,}", f"{norm:.4f}", *(f"{v:.4f}" for v in data["scores"][k]))
        )
    detail, static = common.comparisons(
        fit.METHODS, data, "Does changing both projections retain more answers?"
    )
    return [
        "### What did the clue weights learn from the earlier responses?",
        "",
        "The [clue fit](ACTIVATIONS.md#can-the-same-discrete-protection-restore-the-clue-pathway) uses the same positions and penalties as the protected gate fit. Clue changes the up projection in Project. Joint adds exactly the same codes to Protected, whose gate was already edited. Counter reverses the clue changes on Protected. Norm and code counts cover the up rows only. Each file has 2,386,197,504 parameters and 1,413,442,464 bytes.",
        "",
        "The first error column compares the later response with its target. The remaining columns measure drift relative to Project on original frozen activation inputs. These are root mean squared training errors. The earlier gate edit leaves the inputs to the parallel up projection unchanged on those saved positions.",
        "",
        "| File | Steps | Norm | Answer /256 | Before /256 | Work /2304 | Opening /72 | Later /538 | Other /64 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        *detail,
        *(
            groups.table(r.b.fifth, common.targets("Fifth")["Fifth pairs"], static)
            if static
            else []
        ),
    ]
