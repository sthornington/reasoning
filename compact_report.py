"""Separate effects of physical width changes, preserved head interventions and quantization."""

from statistics import mean

from compact_transfer import ROOT, models, probes, verify
from condition_report import score
from condition_study import check, file
from dispatch_portable import BASE, FORMATS, checked, matched, prose_results
from dispatch_study import ROOT as LOOKUP
from dispatch_study import outcomes
from followups import row, wins
from skills_probe import LAB, digest
from tool_slots import ROOT as SLOTS
from tool_slots import checked as trials
from width_study import SEEDS, read


def report_cases(name):
    identity = read(LAB / name / "export.json")["digest"]
    data = check(read(file(name, "test", "direct")), "test", "direct", identity)
    return score(data["rows"])


def intervention(seed, name, identity, title):
    data = read(ROOT / name / "intervention.json")
    if data["model"] != identity:
        raise ValueError("Unmatched compressed probes")
    for k, _, scan in probes(seed):
        item = data[k]
        if item["scan"] != digest(scan):
            raise ValueError("Wrong scan used for comparison")
        if k == "lookup":
            keys = ("Request catalog", "Request month")
        else:
            keys = ("No calls", "One call")
        for i, question in enumerate(keys):
            cells = []
            for arm in ("baseline", "selected", "random", "reverse"):
                cells.append(f"{mean(v[i] for v in item[arm]):+.2f}")
            yield row(title, question, *cells)


def tool_rows(name, title, ref):
    if not (SLOTS / name / "complete.json").is_file():
        return
    data = trials(name)
    native = data["Prose", "independent"]["rows"]
    native_hits = wins(native)
    for fmt in ("Native", *FORMATS):
        if fmt == "Native":
            before = data["Name", "independent"]["rows"]
            rows = {
                "independent": native,
                "supplied": data["Prose", "supplied"]["rows"],
            }
        else:
            if not (BASE / name / fmt / "complete.json").exists():
                continue
            meta = checked(name, fmt)
            before = matched(name, fmt, meta)["independent"]
            rows = prose_results(name, fmt)
        active = rows["independent"]
        hit = wins(active)
        from research_trial import cases

        side = {q["uid"]: q["above"] for q in cases()}
        upper = sum(side[k] for k in hit)
        if ref and ref["digest"] != data["Prose", "independent"]["digest"]:
            raise ValueError("Mismatched MCP snapshot")
        missed = len(wins(ref["rows"]) - hit) if ref else "–"
        yield row(
            title,
            fmt,
            len(wins(before)),
            len(wins(active, "facts")),
            len(wins(active, "web")),
            len(hit),
            upper,
            len(hit) - upper,
            len(wins(active, paired=True)),
            len(wins(rows["supplied"])),
            missed,
            len(native_hits - hit),
            len(hit - native_hits),
        )


def results():
    physical, causal, tools = [], [], []
    if not (LOOKUP / "teacher/test.json").is_file():
        return []
    teacher = outcomes(read(LOOKUP / "teacher/test.json"), "test")[-1]
    reference = {k for k, v in teacher.items() if v}
    ref = (
        trials("teacher")["Prose", "independent"]
        if (SLOTS / "teacher/complete.json").is_file()
        else None
    )
    for seed in SEEDS:
        for name, title in models(seed).items():
            path = LAB / name / "compact.json"
            if not path.exists():
                continue
            identity = verify(name)
            meta = read(path)
            donor = meta["donor"]
            export = read(LAB / name / "export.json")
            original = read(LAB / donor / "export.json")
            saved = 1 - export["bytes"] / original["bytes"]
            if saved <= 0:
                raise ValueError("No physical reduction")
            if not file(name, "test", "direct").exists():
                continue
            _, claims, _, solved, groups = report_cases(name)
            *_, prior, prior_groups = report_cases(donor)
            scores = ["–", "–"]
            record = LOOKUP / name / "test.json"
            if record.exists():
                d = read(record)
                if d["model"] != identity:
                    raise ValueError("Stale lookup")
                all_correct = {k for k, v in outcomes(d, "test")[-1].items() if v}
                scores = [len(all_correct), len(reference - all_correct)]
            physical.append(
                row(
                    title,
                    f"{export['parameters'] / 1e9:.3f}",
                    f"{export['bytes'] / 1e9:.3f}",
                    f"{saved:.1%}",
                    len(solved),
                    len(solved - prior),
                    len(prior - solved),
                    claims,
                    len(groups),
                    len(prior_groups - groups),
                    *scores,
                )
            )
            if (ROOT / name / "intervention.json").exists():
                causal.extend(intervention(seed, name, identity, title))
            tools.extend(tool_rows(name, title, ref))
    out = [
        "## How much of the transferred behavior survives a smaller file?",
        "",
        "Starting from the 2.63B reader, we keep its attention weights fixed, including the lookup edit where present. We replace all 26 feed-forward blocks with blocks of a uniform width, reconstructed from their shared parent. The 5,120 and 3,072 channel versions use the same procedure. Three quarters of the channels are selected by activation energy. The remaining quarter is selected by how much output error each channel repairs beyond that set. A control shuffles the repair scores. Composition uses no training. The original source files stay read-only and the resulting model is loaded independently.",
        "",
        "We compare the reader alone, the mapped lookup transplant and a transplant trained at random heads. The 384 report decisions are development checks. Gains, losses and bytes saved use the matching wide model. Claims counts unsupported choices. Projects require all 16 decisions. Lookup is a different test of eight actions in each of 48 groups. Miss counts whole groups solved by the direct 120B teacher but lost after compression.",
        "",
    ]
    if not physical:
        return out + [
            "The first physical export awaits its independent evaluation.",
            "",
        ]
    out.extend(
        [
            "| Model | Params B | GB | Saved | Exact | Gained | Lost | Claims | Projects | Projects lost | Lookup | Miss |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            *physical,
            "",
        ]
    )
    if causal:
        out.extend(
            [
                "### Are the same attention heads still useful?",
                "",
                "We repeat the signed 20% interventions at the original locations after narrowing, without selecting new heads. Baseline measures the unedited contrast in log odds. The last three columns give changes relative to that baseline. We require exact restoration after each intervention. The first two rows use 16 report projects and the next two use 32 lookup groups. A stronger contrast does not guarantee a correct action.",
                "",
                "| Model | Contrast | Baseline | Selected | Random | Reversed |",
                "|---|---|---:|---:|---:|---:|",
                *causal,
                "",
            ]
        )
    if tools:
        out.extend(
            [
                "### Can the standalone file still use both tools?",
                "",
                "Original uses the standard syntax example. The remaining scores use the same prose instructions and tool records on each runtime. At least and Below count correct decisions by threshold direction, twelve each. Pairs require both decisions on the same record. Read supplies the records. Miss compares to the direct teacher in prose. Lost and gained compare to the same native compressed checkpoint in prose. [Runtime measurements](reports/binding.md#do-tool-decisions-survive-export-and-quantization) report size, routing latency and buffers separately.",
                "",
                "| Model | Format | Original | Card | Month | Prose / 24 | At least | Below | Pairs / 12 | Read | Miss | Lost | Gained |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                *tools,
                "",
            ]
        )
    return out
