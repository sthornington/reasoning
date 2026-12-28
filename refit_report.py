"""Report projection repairs after reload, separately from independent behavior."""

import math

import month_progress as mp
import preserve_report as pr
import projection_refit as r
from followups import row
from width_study import read


def report():
    rows, files, behavior, cost = [], ["teacher"], [], []
    for n in (14, 24):
        if not r.marker(n).exists():
            continue
        base = r.pg.base(n)
        variants = r.keys(n)
        cfg = r.checked(variants[0])
        results = read(r.marker(n))["results"]
        arms = [base, *variants]
        files.extend(arms)
        local = results[base]["local"]
        for k in arms:
            item = results[k]
            scores = item["tests"]
            ratio = math.sqrt(
                sum(v[0] for v in item["local"]) / sum(v[0] for v in local)
            )
            rows.append(
                row(
                    r.t.FILES[k],
                    f"{cfg['parameters']:,}",
                    f"{cfg['bytes']:,}",
                    f"{ratio:.4f}",
                    *(
                        v
                        for panel in ("checked", "direct")
                        for v in (f"{scores[panel][1]:.4f}", scores[panel][4])
                    ),
                )
            )
        for baseline in (base, variants[0]):
            a, b = mp.comparisons(
                baseline, [baseline, *[k for k in variants if k != baseline]]
            )
            if a:
                behavior += [
                    f"Relative to {r.t.FILES[baseline]}.",
                    "",
                    "| Panel | File | Task | Reference | Solved | Kept | Missed | Gained | Lost | All lost |",
                    "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
                    *a,
                    "",
                ]
                if baseline == base:
                    cost += b
    if not rows:
        return []
    out = [
        "### Can refitting the surviving projections recover both widths?",
        "",
        "The [refit protocol](ACTIVATIONS.md#can-refitting-the-surviving-projections-recover-both-widths) fixes the retained channels. Repack only measures a second round of quantization. Each fit uses the same intact target, with either the intact inputs or the inputs produced by the preceding repacked edits. Local compares layer error on intact inputs with the unmodified cut. Work and Direct measure end-to-end error in how hidden states respond to a changed premise, relative to the intact response. Lower is better. Pair scores require both first differing tokens to be correct, with any common answer prefix supplied. Work also supplies the calculation.",
        "",
        "| File | Parameters | Bytes | Local | Work error | Pairs /32 | Direct error | Pairs /64 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]
    if behavior:
        out += [
            "Independent searches require a correct decision with the shortest permitted tool sequence. First actions cover 120 search tasks. Reading supplies the records on 24 other tasks.",
            "",
            "| Tokens | File | Web | Database | Answer | Invalid | Cutoff | Right | Done | Pairs /60 | Reading /24 |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *pr.actions(files),
            "",
            "Gained and lost track individual 120B successes. All lost also includes regressions on tasks the teacher missed. Unaided reasoning requires complete generated answers. Pending runs are omitted.",
            "",
            *behavior,
            "| Panel | File | Runtime buffers MiB | Total batch seconds |",
            "|---|---|---:|---:|",
            *cost,
            "",
        ]
    return out
