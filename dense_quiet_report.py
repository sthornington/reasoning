"""Compare static adapter updates and autonomous performance on identical items."""

from statistics import mean

import dense_quiet_trial as t
import dense_tile_report as tiles
from followups import row
from width_study import read

a, f, v, s = t.a, t.fit, t.v, t.study
h, pairs, iso = tiles.h, tiles.pairs, tiles.t.i
BARE, START = "bare", "original"


def errors(doc):
    result = {}
    for arm in f.q.ARMS:
        values = [z["errors"][arm] for z in doc["sites"]]
        leak, tool = (mean(seq) for seq in zip(*values, strict=True))
        result[arm] = (leak, tool, (leak + tool) / 2, [mean(z) for z in values])
    return result


def local(layouts):
    rows, costs = [], []
    for k in layouts:
        data = f.checked(k, deep=True)
        stats = errors(data)
        first = stats[f.q.DUAL]
        for arm, (leak, tool, both, sites) in stats.items():
            wins = sum(x < y for x, y in zip(first[3], sites, strict=True))
            rows.append(
                row(
                    k,
                    arm,
                    *(f"{x:.5f}" for x in (leak, tool, both)),
                    wins if arm != f.q.DUAL else "–",
                )
            )
        costs.append(
            row(
                k,
                f"{a.sizes(k):,}",
                f"{a.p.paths(k)[0].stat().st_size:,}",
                f"{data['parameters']:,}",
                f"{data['bytes']:,}",
            )
        )
    return [
        "### Can the search update stay quiet on reasoning inputs?",
        "",
        "The [fixed adapter test](ACTIVATIONS.md#can-a-fixed-search-adapter-protect-the-reasoning-path) changes the input rows at 16 sites. Dual uses bare states for reasoning and original adapted states for tools. Active uses adapted states throughout. Permuted shuffles which histories to protect. Matched rescales the original update at each site to give the same total output energy on the fit mixture as Dual.",
        "",
        "Each number averages 16 ratios on 256 histories held out from this fit. Leakage is the remaining squared update on reasoning states. Tool error is the squared difference from the original update on tool states. Both are divided by original response energy for that task. Lower is better. Mean gives them equal weight. Wins counts sites where Dual has a lower mean than that control. The three layouts share questions and parent weights.",
        "",
        "| Layout | Fit | Leakage | Tool error | Mean | Dual wins /16 |",
        "|---|---|---:|---:|---:|---:|",
        *rows,
        "",
        "Each export has the same rank and size as its starting adapter. Every row was read back and replacing the edited bytes reproduced the original file exactly. Width counts feed-forward channels per layer. Base and adapter bytes are separate.",
        "",
        "| Layout | Width | Base bytes | Adapter parameters | Adapter bytes |",
        "|---|" + "---:|" * 4,
        *costs,
        "",
    ]


def bare(k, mode, panel):
    if k != a.WIDE:
        return iso.marker(k, iso.BARE, mode), iso.checked(
            iso.key(k, iso.BARE), mode, inputs=panel
        )
    if mode == v.TOOLS:
        return iso.t.marker(iso.c.PARENT, "direct"), iso.t.checked(
            iso.c.PARENT, "direct"
        )
    return h.marker(iso.c.PARENT), h.checked(iso.c.PARENT, panel)


def lost_steps(start, current, gold, stages):
    lost = (start - current) & gold
    first = pairs.audit.counts(stages, lost)
    if pairs.audit.CODES[:4] != tiles.lookups.FIRST_FAILURE or first[-1]:
        raise ValueError("Losses include successful cases")
    return [len(lost), sum(first[:4]), *first[4:-1]]


def conservation(gold, bare, adapted, edited):
    groups = (
        gold & bare & adapted,
        (gold & bare) - adapted,
        (gold & adapted) - bare,
        gold - (bare | adapted),
    )
    if sum(map(len, groups)) != len(gold) or set.union(*groups) != gold:
        raise ValueError("Incomplete baseline partition")
    return [f"{len(g & edited)}/{len(g)}" if g else "–" for g in groups]


def comparisons(layouts, mode, teachers, *, exchange=None, title=None, legend=None):
    source = exchange or t
    study = source.study
    tool = mode == v.TOOLS
    if tool:
        panel = None
        cat = read(pairs.g.h.x.h.SNAPSHOT)
        panels = {k: pairs.keys(k, cat) for k in pairs.TESTS}

        def groups(scores):
            return {
                **scores,
                **{
                    k + " pairs": pairs.paired(ps, scores[k])
                    for k, ps in panels.items()
                },
            }

        refs = [
            (b, groups(scores)) for b, scores in zip((24, 768), teachers(), strict=True)
        ]
    else:
        panel = h.dataset()
        qs = panel[0][0]
        draws = [{q.uid.rsplit("-", 1)[0] for q in qs[i : i + 112]} for i in (0, 112)]
        if any(len(d) != 56 for d in draws) or draws[0] & draws[1]:
            raise ValueError("Invalid task split")

        def groups(scores):
            return {
                **scores,
                **{f"draw {j}": d & scores["unaided"] for j, d in enumerate(draws, 1)},
            }

        refs = [(768, groups(h.checked(h.TEACHER, panel)))]
    summary, detailed, calls, failures = [], [], [], []
    repairs = []
    conservation_rows = []
    paired_edits = []
    for k in layouts:
        if not t.st.reference(k, mode).exists():
            continue
        files = {
            BARE: bare(k, mode, panel),
            START: (t.st.reference(k, mode), t.st.original(k, mode, panel)),
        }
        if exchange:
            files["dual"] = (
                s.marker(k, "dual", mode),
                s.checked(s.key(k, "dual"), mode, inputs=panel),
            )
        for arm in source.ORDER:
            path = study.marker(k, arm, mode)
            if path.exists():
                files[arm] = path, study.checked(study.key(k, arm), mode, inputs=panel)
        if not exchange and f.q.ACTIVE in files:
            dual, active = (groups(files[arm][1]) for arm in (f.q.DUAL, f.q.ACTIVE))
            for name, gold in refs[-1][1].items():
                x, y = dual[name], active[name]
                paired_edits.append(
                    row(
                        k,
                        name,
                        len(x),
                        len(y),
                        len(gold),
                        len(gold & x & y),
                        len(gold & (x - y)),
                        len(gold & (y - x)),
                        len(gold - (x | y)),
                    )
                )
        base = groups(files[BARE][1])
        adapted = groups(files[START][1])
        start = groups(files["dual" if exchange else START][1])
        if exchange and tool:
            dual_steps = pairs.audit.stages(*files["dual"])
        for arm, (path, hits) in files.items():
            now = groups(hits)
            doc = read(path)
            if tool:
                _, stats = tiles.lookups.openings(path, hits, panels)
                calls.append(row(k, arm, *stats))
                if arm in source.ORDER:
                    steps = pairs.audit.stages(path, hits)
                    if exchange:
                        repairs.append(
                            row(
                                k,
                                arm,
                                *lost_steps(
                                    now["search"],
                                    start["search"],
                                    refs[1][1]["search"],
                                    dual_steps,
                                ),
                            )
                        )
                    failures.append(
                        row(
                            k,
                            arm,
                            *lost_steps(
                                start["search"],
                                now["search"],
                                refs[1][1]["search"],
                                steps,
                            ),
                        )
                    )
                names = ("search", "search pairs", "reading", "reading pairs")
                info = doc["data"]
                seconds = sum(info[j]["seconds"] for j in ("first", "second"))
            else:
                names = ("unaided", "draw 1", "draw 2", "evidence", "games")
                info = doc
                seconds = sum(dt for dt, _ in info["calls"])
            summary.append(
                row(
                    k,
                    arm,
                    *(len(now[n]) for n in names),
                    f"{sum(info['buffers'].values()):,.2f}",
                    f"{seconds:.2f}",
                )
            )
            if arm in source.ORDER and arm != t.st.RESET:
                for name in names:
                    counts = conservation(
                        refs[-1][1][name], base[name], adapted[name], now[name]
                    )
                    conservation_rows.append(row(k, arm, name, *counts))
            for budget, ref in refs:
                for name, gold in ref.items():
                    detailed.append(
                        row(
                            k,
                            arm,
                            budget,
                            name,
                            *tiles.compare(gold, start[name], now[name]),
                            len((gold & base[name]) - now[name]),
                        )
                    )
    if not summary:
        return []
    lines = [
        "### Did the fixed edits preserve independent tool decisions?"
        if tool
        else "### Did the fixed edits recover unaided reasoning?",
        "",
        "All students had 24 tokens per action. Both requires correct opposing decisions with valid actions and citations. The 120B teacher had either 24 tokens or up to 768. A correct start requires the right tool and key in the required order. Extra calls count readings where all necessary evidence was already supplied."
        if tool
        else "All files had up to 768 tokens per turn. Each unaided pair requires both answers. The two draws have 48 pairs each. Evidence and interactive games are separate.",
        "",
        "Original uses the starting adapter. Restore requires exact replay after testing all edits. Rows appear after verification. Reported buffers and total generation time cover the whole panel. Early termination changes the work done.",
        "",
        "| Layout | File | Search /192 | Both /96 | Reading /48 | Both /24 | MiB | Seconds |"
        if tool
        else "| Layout | File | Unaided /96 | First /48 | Second /48 | Evidence /16 | Games /24 | MiB | Seconds |",
        "|---|---|" + "---:|" * (6 if tool else 7),
        *summary,
        "",
        *(
            [
                "| Layout | File | Correct /192 | Wrong tool | Wrong key | Answer | Invalid or cut | Paired starts /96 | Extra calls /48 |",
                "|---|---|" + "---:|" * 7,
                *calls,
                "",
                *(
                    [
                        "Among complete searches solved by both the starting adapter and the deliberating teacher, where did an edit first fail? Opening includes all first-call errors. Later means an incorrect required follow-up. Extra means another call after obtaining all evidence. Citation includes the record and the reported value.",
                        "",
                        "| Layout | File | Lost | Opening | Later | Extra | Invalid or cut | Citation | Verdict |",
                        "|---|---|" + "---:|" * 7,
                        *failures,
                        "",
                    ]
                    if failures
                    else []
                ),
            ]
            if tool
            else []
        ),
        "Kept and Missed partition the teacher's successes. Extra counts successes beyond them. Gained and Lost compare teacher successes with those retained by the original adapted file. Lost from bare uses the unadapted file as the reference instead. Counts overlap across tasks and budgets.",
        "",
        "| Layout | File | Budget | Test | Solved | Teacher | Kept | Missed | Extra | Gained | Lost | Lost from bare |",
        "|---|---|---:|---|" + "---:|" * 8,
        *detailed,
        "",
    ]

    if repairs:
        lines.extend(
            [
                "Where did Dual first fail on the searches recovered by each file? Include only complete searches also solved by the deliberating teacher. Extra means the student had the evidence but asked for another lookup.",
                "",
                "| Layout | File | Recovered | Opening | Later | Extra | Invalid or cut | Citation | Verdict |",
                "|---|---|" + "---:|" * 7,
                *repairs,
                "",
            ]
        )
    if paired_edits:
        lines.extend(
            [
                "The two fits change which reasoning states are used when estimating the input rows. Dual and Active count all correct answers. The final four columns partition the deliberating teacher’s successes on the same items.",
                "",
                "| Layout | Test | Dual | Active | Teacher | Shared | Dual only | Active only | Neither |",
                "|---|---|" + "---:|" * 7,
                *paired_edits,
                "",
            ]
        )
    if conservation_rows:
        lines.extend(
            [
                "For each test, split the deliberating teacher’s successes by which starting files solved them. Each fraction gives how many the edited file solved in that group. Both means both starting files. Neither shows successes gained beyond the two. A dash marks an empty group. The same edits stay active across tasks.",
                "",
                "| Layout | File | Test | Both | Bare only | Original adapter only | Neither |",
                "|---|---|---|---:|---:|---:|---:|",
                *conservation_rows,
                "",
            ]
        )
    if exchange:
        lines[0] = title or (
            "### Did one layer recover complete searches?"
            if tool
            else "### Did one layer protect unaided reasoning?"
        )
        lines.insert(
            2,
            legend or "High, Weak and Low exchange a single site in Dual. Reverse imports the high site into Original. All changes and the loss breakdown use Dual as the baseline, including for Reverse. Restore reopens Original.",
        )
        lines.insert(3, "")
        lines = [
            z.replace(
                "the starting adapter and the deliberating teacher",
                "Dual and the deliberating teacher",
            ).replace("retained by the original adapted file", "retained by Dual")
            for z in lines
        ]
    return lines


def report(teachers):
    layouts = [k for k in a.LAYOUTS if f.marker(k).exists()]
    if not layouts:
        return []
    return [
        *local(layouts),
        *comparisons(layouts, v.TOOLS, teachers),
        *comparisons(layouts, v.THINK, teachers),
    ]
