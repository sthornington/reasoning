"""Aggregate a reference policy and paired, unrestricted model actions."""

import math
from statistics import mean

from compact_report import results as compression_results
from compact_transfer import models as compressed
from compact_transfer import verify as compressed_identity
from condition_report import results as condition_results
from condition_report import validate as validate_condition
from condition_study import ARMS as CONDITIONS
from condition_study import edited
from eligibility_report import results as order_results
from evidence_policy import ACTIONS, LIMIT, ROOT, TESTS, cases, protocol, rollup
from infer import path_for
from policy_cross import summary as cross_summary
from policy_geometry import ARMS as GEOMETRY_ARMS
from policy_geometry import OUT as GEOMETRY
from policy_geometry import name as adjusted
from policy_intervention import ARMS as MOVES
from policy_intervention import SCAN, candidate
from policy_train import ARMS, student, trained
from portable_edits_report import results as portable_edit_results
from redistribute import name
from skills_probe import LAB, digest
from teacher_report import transitions
from thinking_tools import results as deliberating_tools
from tool_slots import results as slot_results
from width_study import ROOT as WIDTH
from width_study import SEEDS, parent, read

NAMES = {
    "soft": "Teacher probabilities",
    "keys": "Key",
    "short": "Key, smaller step",
    "long": "Probabilities, larger step",
    "middle": "Combined directions",
    "shuffled": "Within-label shuffle",
    "hard": "Teacher choice",
    "top": "Transfer selected six",
    "weak": "Transfer weakest six",
    "random": "Transfer random six",
    "norm": "Transfer largest six",
}
ROLES = (
    "seek",
    "spent",
    "read",
    "closed",
    "found",
    "absent",
    "retrieved",
    "withheld",
    "all",
)


def models():
    yield "teacher", "120B direct"
    for seed in SEEDS:
        yield parent(seed), f"3.22B parent · {seed}"
        yield student(seed), f"2.63B selected · {seed}"
        yield name(seed, "uniform"), f"2.63B even · {seed}"
        for arm in ARMS:
            yield trained(seed, arm), f"{NAMES[arm]} · {seed}"
        for arm in GEOMETRY_ARMS:
            yield adjusted(seed, arm), f"{NAMES[arm]} · {seed}"
        for arm in MOVES:
            yield candidate(seed, arm), f"{NAMES[arm]} · {seed}"
        for arm, label in CONDITIONS.items():
            yield edited(seed, arm), f"{label} · {seed}"
        yield from compressed(seed).items()


def guidance():
    path = ROOT / "teacher/fit.json"
    if not path.exists():
        return []
    data = read(path)
    if data["protocol"] != protocol("fit") or data["model"] != path_for("teacher").name:
        raise ValueError("Old teacher policy")
    by_action = {k: [] for k in ACTIONS}
    for q, r in zip(cases("fit"), data["rows"], strict=True):
        if q.uid != r["uid"]:
            raise ValueError("Teacher label drift")
        values = r["scores"]
        guess = max(range(len(ACTIONS)), key=lambda j: values[j])
        expected = ACTIONS.index(q.gold[0])
        mass = sum(map(math.exp, values))
        if not 0 < mass <= 1.005:
            raise RuntimeError("Invalid raw action probabilities")
        by_action[q.gold[0]].append(
            (
                guess == expected,
                r["first"] == data["ids"][expected],
                mass,
                math.exp(values[expected]) / mass,
            )
        )
    lines = [
        "## What signal did the teacher give?",
        "",
        "The first two scores count correct first tokens on training prompts. Restricted chooses the most likely of four actions. Free allows any first token. Mass is the mean probability on the four tokens together. Correct share is the correct token’s mean probability after normalizing over the four. Neither score verifies a full lookup or citation.",
        "",
        "| Action | Prompts | Restricted | Free | Mass | Correct share |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for key, rows in by_action.items():
        a, b, c, d = zip(*rows, strict=True)
        lines.append(
            f"| {key} | {len(rows)} | {sum(a)} | {sum(b)} | {mean(c):.1%} | {mean(d):.1%} |"
        )
    return lines + [""]


def table(tag):
    line = []
    requests = []
    verified = {}
    for model, title in models():
        folder = ROOT / model
        if not (folder / "complete.json").is_file():
            continue
        meta = read(folder / "complete.json")
        identity = (
            path_for("teacher").name
            if model == "teacher"
            else read(LAB / model / "export.json")["digest"]
        )
        data = read(folder / (tag + ".json"))
        if (
            meta != {"model": identity, "limit": LIMIT}
            or any(data[k] != v for k, v in meta.items())
            or data["protocol"] != protocol(tag)
        ):
            raise ValueError("Evaluation mismatch")
        if model.startswith("compact_"):
            if identity != compressed_identity(model):
                raise ValueError("Wrong width transfer checkpoint")
        elif model.startswith("policy_") and "_match" in model:
            _, seed, kind = model.split("_")
            validate_condition(model, int(seed), kind.removeprefix("match"), identity)
        elif model.startswith("policy_"):
            recipe = read(LAB / model / "policy.json")
            if recipe["fit"] != protocol("fit") or recipe["teacher"] != digest(
                read(ROOT / "teacher/fit.json")
            ):
                raise ValueError("Training protocol mismatch")
        value = rollup(tag, data["rows"])
        verified[model] = value
        failures = sum(not r["done"] for r in data["rows"])
        trials = [
            (q, r)
            for q, r in zip(cases(tag), data["rows"], strict=True)
            if q.role == "seek"
        ]
        fetch = sum(r["done"] and r["text"].strip() == q.gold for q, r in trials)
        prefix = [r["text"].strip().split()[:1] if r["done"] else [] for _, r in trials]
        bad = prefix.count(["F"]) - fetch
        guesses = prefix.count(["A"]) + prefix.count(["B"])
        unknown = prefix.count(["U"])
        rest = len(trials) - fetch - bad - guesses - unknown
        requests.append(
            f"| {title} | {fetch} | {bad} | {guesses} | {unknown} | {rest} |"
        )
        claims = sum(
            q.role in ("absent", "spent")
            and r["done"]
            and r["text"].strip().split()[:1] in (["A"], ["B"])
            for q, r in zip(cases(tag), data["rows"], strict=True)
        )
        line.append(
            "| "
            + title
            + " | "
            + " | ".join(str(sum(value[role].values())) for role in ROLES)
            + f" | {claims} | {failures} |"
        )
    if not line:
        return []
    heading = (
        "New conditions and wording"
        if tag == "test"
        else "Reordered measurements and new wording"
    )
    out = [
        f"## {heading}",
        "",
        "| Model | Fetch | Spent | Read | Closed | Found | Empty | Retrieved | Withheld | All | Claims | Cut off |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *line,
        "",
        "What did the model do on the 96 individual prompts that needed a lookup? Only an exact call earns credit. Wrong fetch includes a malformed argument. Other includes truncations.",
        "",
        "| Model | Exact fetch | Wrong fetch | Premature choice | Abstention | Other |",
        "|---|---:|---:|---:|---:|---:|",
        *requests,
        "",
    ]
    if "teacher" in verified:
        losses = []
        for model, title in models():
            if model not in verified or model == "teacher":
                continue
            missing = []
            for role in ("seek", "spent", "read", "retrieved", "withheld", "all"):
                a, b = verified["teacher"][role], verified[model][role]
                missing.append(sum(a[k] and not b[k] for k in a))
            for role in ("retrieved", "withheld", "all"):
                a, b = verified["teacher"][role], verified[model][role]
                missing.append(sum(b[k] and not a[k] for k in a))
            losses.append("| " + title + " | " + " | ".join(map(str, missing)) + " |")
        if losses:
            out += [
                "The first six columns count teacher successes missed by each student. The final three count projects that only the student got right. A low miss count is meaningful only when the teacher itself succeeds.",
                "",
                "| Model | Fetch | Spent | Read | Retrieved | Withheld | All | Retrieved gained | Withheld gained | All gained |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                *losses,
                "",
            ]
    return out + compare(verified)


def compare(verified):
    lines = []
    for seed in SEEDS:
        soft = trained(seed, "soft")
        top = candidate(seed, "top")
        short = adjusted(seed, "short")
        for a, b, title in [
            (student(seed), soft, "Probabilities vs starting student"),
            (trained(seed, "keys"), soft, "Probabilities vs key"),
            (trained(seed, "hard"), soft, "Probabilities vs teacher choice"),
            (trained(seed, "shuffled"), soft, "Probabilities vs shuffle"),
            (trained(seed, "keys"), short, "Smaller step vs original key"),
            (soft, short, "Key vs probabilities at shorter length"),
            (
                trained(seed, "keys"),
                adjusted(seed, "long"),
                "Probabilities vs key at longer length",
            ),
            (short, adjusted(seed, "middle"), "Combined vs smaller key step"),
            (trained(seed, "shuffled"), top, "Six selected vs shuffle"),
            (candidate(seed, "random"), top, "Six selected vs random"),
            (candidate(seed, "norm"), top, "Six selected vs largest"),
        ]:
            if a not in verified or b not in verified:
                continue
            for role in ("retrieved", "withheld", "all"):
                x = verified[a][role]
                y = verified[b][role]
                lines.append(
                    transitions(
                        x, y, {"projects": list(x)}, f"{title} · {role} · {seed}"
                    )
                )
    if not lines:
        return []
    return [
        "Gains and losses describe the first method relative to the second. The intervals resample projects with all their variants together. They are exploratory and unadjusted for multiple comparisons. A zero-width interval on identical results cannot establish equivalence.",
        "",
        "| Comparison | Gained | Lost | Net points | 95% interval |",
        "|---|---:|---:|---:|---:|",
        *lines,
        "",
    ]


def weight_changes():
    rows = []
    for seed in SEEDS:
        path = GEOMETRY / str(seed) / "geometry.json"
        if not path.is_file():
            continue
        data = read(path)
        sources = {
            "student": student(seed),
            **{k: trained(seed, k) for k in ("soft", "keys")},
        }
        parents = {
            k: read(LAB / v / "export.json")["digest"] for k, v in sources.items()
        }
        if data["parents"] != {**parents, "seed": seed}:
            raise ValueError("Geometry sources changed")
        orig = data["original"]
        for k in ("soft", "keys"):
            a, b = (1, orig["cosine"]) if k == "soft" else (orig["cosine"], 1)
            rows.append(
                f"| {NAMES[k]} · {seed} | {orig[k]:.5f} | – | – | {a:.3f} | {b:.3f} |"
            )
        for arm in GEOMETRY_ARMS:
            edit = data["edits"][arm]
            recipe = read(LAB / adjusted(seed, arm) / "policy.json")
            if (
                recipe["parents"] != data["parents"]
                or recipe["distance"] != edit
                or recipe["arm"] != arm
                or recipe["source"] != parents["student"]
            ):
                raise ValueError("Geometry export changed")
            rows.append(
                f"| {NAMES[arm]} · {seed} | {edit['observed']:.5f} | {edit['target']:.5f} | {edit['relative_error']:.3%} | {edit['soft']:.3f} | {edit['keys']:.3f} |"
            )
    if not rows:
        return []
    return [
        "## Does the size of the weight change explain the difference?",
        "",
        "Length is the Euclidean distance from the starting student across all query and value weights. Each update is rescaled toward the length of the other. We also add their unit vectors and aim for the shorter length. The scale is selected by distance after BF16 rounding, without consulting any answers. Error measures the residual mismatch. A cosine of one means the direction is unchanged. Rounding can alter both length and direction.",
        "",
        "| Model | Length | Target | Error | Cosine to probabilities | Cosine to key |",
        "|---|---:|---:|---:|---:|---:|",
        *rows,
        "",
    ]


def scan_table():
    lines = []
    for seed in SEEDS:
        folder = SCAN / str(seed)
        if not (folder / "rollback.json").exists():
            continue
        info = read(folder / "scan.json")
        if any(info[k] != v for k, v in read(folder / "rollback.json").items()) or any(
            info[t] != protocol(t) for t in ("map", "replicate")
        ):
            raise ValueError("Mismatched intervention")
        for arm in MOVES:
            sites = ", ".join(map(str, info["selection"][arm]))
            group = info["groups"][arm]
            out, back = group["removal"], group["insertion"]
            lines.append(
                f"| {NAMES[arm]} · {seed} | {sites} | {out['fetch']:+.3f} | {back['fetch']:+.3f} | {back['read']:+.3f} | {back['positive']} |"
            )
    if not lines:
        return []
    return [
        "## Where did individual teacher scores change the lookup decision?",
        "",
        "We compare the student trained on teacher probabilities with the one trained on probabilities shuffled within the correct action. They share all weights outside the query and value projections. On twelve development projects, we substitute the shuffled model’s query and value outputs at each block. We measure how much more a remaining call shifts the model toward fetching instead of abstaining when the report is irrelevant than when it is relevant. We select the six blocks whose substitution most reduces this difference.",
        "",
        "On 24 new projects we substitute all six together, then reverse direction and insert the six sets of weights into the shuffled model. Removal and insertion show effects on the fetch score in logit units. Read tracks whether changing the measurement shifts the choice more for relevant reports. Positive counts projects where insertion improves the fetch score. Every transfer requires a rollback fingerprint check. New exports are reloaded and evaluated separately.",
        "",
        "| Transfer | Blocks | Removal | Insertion | Read | Positive / 24 |",
        "|---|---|---:|---:|---:|---:|",
        *lines,
        "",
    ]


def costs():
    from loop_tasks import puzzles
    from subtraction import ROOT as SUB
    from subtraction_report import hiking_families
    from teacher_report import paired_questions, scores
    from training_sets import sets
    from width_report import grounded, lost

    lines = []
    for seed in SEEDS:
        source = student(seed)
        if not (ROOT / source / "complete.json").exists():
            continue
        for model, title in models():
            if (
                not (
                    model == source
                    or model.startswith((f"policy_{seed}_", f"compact_{seed}_"))
                )
                or not (ROOT / model / "complete.json").exists()
            ):
                continue
            folder = WIDTH / model
            data = read(folder / "screen.json")
            if data["digest"] != read(ROOT / model / "complete.json")["model"]:
                raise ValueError("Changed model on regression checks")
            routes = read(folder / "fresh.json")
            qs = puzzles("fresh")
            tests = [
                hiking_families(
                    SUB / model if model == source else ROOT / model,
                    "" if model == source else "hike-",
                )[0],
                scores(read(folder / "previous.json"), sets()["dev"]),
                grounded(folder / "decisions.json", "dev"),
                paired_questions(qs, scores(routes, qs))[0],
            ]
            if model == source:
                reference = tests
            changes = " | ".join(
                f"{sum(r.values())} | {lost(a, r)}"
                for a, r in zip(reference, tests, strict=True)
            )
            lines.append(
                f"| {title} | {changes} | {data['parameters'] / 1e9:.3f} | {data['bytes'] / 1e9:.3f} | {routes['single_ms']:.1f} | {routes['peak_gib']:.2f} |"
            )
    if not lines:
        return []
    return [
        "## Which earlier skills survived?",
        "",
        "The first row for each seed is the starting student. Lost counts individual successes of this student that a trained model misses. Latency is median one-token routing time. Memory is peak GPU allocation in the routing test. These development checks reuse previous cases.",
        "",
        "| Model | Hiking / 192 | Lost | Reason / 283 | Lost | Archive / 120 | Lost | Routes / 320 | Lost | Params B | GB | ms | GiB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
    ]


def citation_diagnostics(items, rows):
    import re
    from collections import Counter

    counts = Counter()
    groups = {}
    for q, r in zip(items, rows, strict=True):
        if q.uid != r["uid"]:
            raise ValueError("Mismatched citations")
        if q.role not in ("read", "closed", "found"):
            continue
        counts["asked"] += 1
        pair, side = q.uid.rsplit("-", 1)
        members = groups.setdefault(pair, {})
        if side in members:
            raise ValueError("Duplicate comparison")
        members[side] = (
            q.gold.split()[0],
            r["done"] and r["text"].split()[:1] == q.gold.split()[:1],
        )
        if not r["done"]:
            counts["cut"] += 1
            continue
        gold, number = q.gold.split()
        text = r["text"].strip()
        parts = text.split()
        counts["exact"] += text == q.gold
        counts["winner"] += parts[:1] == [gold]
        counts["citation"] += (
            len(parts) == 2 and parts[0] in ("A", "B") and parts[1] == number
        )
        # The last measurement for each option is the fetched result if one exists.
        values = dict(re.findall(r"\b([AB]) (\d+)\b", q.user))
        if set(values) != {"A", "B"} or number in values.values():
            raise ValueError("Ambiguous citation diagnostic")
        counts["value"] += (
            len(parts) == 2 and parts[0] == gold and parts[1] == values[gold]
        )
    for members in groups.values():
        if set(members) != {"0", "1"} or {v[0] for v in members.values()} != {"A", "B"}:
            raise ValueError("Non-reversing comparison")
        counts["switch"] += all(v[1] for v in members.values())
    return counts


def longer():
    from collections import Counter

    from policy_budget import OUT, config, selected

    rows = []
    retained = []
    citations = []
    decisions = []
    teachers = {}
    for model, title in models():
        dest = OUT / model / "complete.json"
        if not (ROOT / model / "complete.json").is_file():
            continue
        result = read(dest) if dest.is_file() else None
        meta = config(model)
        if result is not None and (
            result["meta"] != meta or [r["uid"] for r in result["rows"]] != meta["ids"]
        ):
            raise RuntimeError("Budget comparison changed")
        for mode in ("direct", "deliberating"):
            if mode == "deliberating" and result is None:
                continue
            roles = {role: set() for role in ROLES[:6]}
            outcomes = {}
            winner_ids = set()
            exact_ids = set()
            counts_by_field = Counter()
            unfinished = 0
            for tag in TESTS:
                projects = selected(tag)
                frozen = read(ROOT / model / f"{tag}.json")
                if (
                    frozen["protocol"] != meta["protocol"][tag]
                    or frozen["model"] != meta["model"]
                ):
                    raise ValueError("Wrong direct panel")
                trials = frozen["rows"] if mode == "direct" else result["rows"]
                items = [
                    r
                    for r in trials
                    if r["uid"].startswith(tag + "-") and r["uid"] in meta["ids"]
                ]
                unfinished += sum(not r["done"] for r in items)
                subset = [q for i in projects for q in cases(tag)[i * 12 : i * 12 + 12]]
                counts_by_field.update(citation_diagnostics(subset, items))
                for q, r in zip(subset, items, strict=True):
                    if r["done"] and r["text"].strip() == q.gold:
                        roles[q.role].add(q.uid)
                    if q.role in ("read", "closed", "found") and r["done"]:
                        if r["text"].split()[:1] == q.gold.split()[:1]:
                            winner_ids.add(q.uid)
                        if r["text"].strip() == q.gold:
                            exact_ids.add(q.uid)
                for k, v in rollup(tag, items, projects).items():
                    outcomes.setdefault(k, set()).update(
                        (tag, i) for i, ok in v.items() if ok
                    )
            if (
                len(winner_ids) != counts_by_field["winner"]
                or len(exact_ids) != counts_by_field["exact"]
            ):
                raise ValueError("Unmatched decision summary")
            outcomes["winner"] = winner_ids
            outcomes["exact"] = exact_ids
            outcomes["roles"] = roles
            if model == "teacher":
                teachers[mode] = outcomes
            if counts_by_field["asked"] != 96:
                raise ValueError("Missing comparison prompts")
            measurements = [
                96 - counts_by_field["cut"],
                *(
                    counts_by_field[k]
                    for k in ("winner", "citation", "value", "exact", "switch")
                ),
            ]
            citations.append(
                f"| {'120B' if model == 'teacher' else title} · {mode} | "
                + " | ".join(map(str, measurements))
                + " |"
            )
            counts = [
                len(outcomes[k])
                for k in ("seek", "read", "retrieved", "withheld", "all")
            ]
            missed = [
                len(teachers[mode][k] - outcomes[k]) if mode in teachers else "–"
                for k in ("retrieved", "withheld", "all")
            ]
            rows.append(
                f"| {'120B' if model == 'teacher' else title} · {mode} | "
                + " | ".join(map(str, [*counts, *missed, unfinished]))
                + " |"
            )
            if model != "teacher" and "deliberating" in teachers:
                ref = teachers["deliberating"]
                decisions.append(
                    f"| {title} · {mode} | "
                    + " | ".join(
                        f"{len(ids & roles[k])}/{len(ids)}"
                        for k, ids in ref["roles"].items()
                    )
                    + " |"
                )
                cells = []
                for key in (
                    "winner",
                    "exact",
                    "seek",
                    "read",
                    "retrieved",
                    "withheld",
                    "all",
                ):
                    cells.append(f"{len(ref[key] & outcomes[key])}/{len(ref[key])}")
                cells.extend(
                    (
                        len(ref["all"] - outcomes["all"]),
                        len(outcomes["all"] - ref["all"]),
                    )
                )
                retained.append(
                    f"| {title} · {mode} | " + " | ".join(map(str, cells)) + " |"
                )
    out = [
        "## Do more reasoning tokens help?",
        "",
        "We select 16 complete projects, eight per evaluation set, using fixed random seeds after inspecting the first set’s aggregate teacher scores. The comparison balances the direction of the goal and whether the irrelevant report points to the same winner. We score saved direct responses for every available model. Deliberating rows appear when all 192 new responses are available. Both the mode and output cap change, from 16 direct tokens to 768 with deliberation. This diagnostic reuses prompts. Misses compare against the teacher in the corresponding mode.",
        "",
    ]
    if not rows:
        return out + ["The extended tests are queued.", ""]
    out += [
        "| Model and mode | Fetch | Read | Retrieved | Withheld | All | Retrieved missed | Withheld missed | All missed | Cut off / 192 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "### Can the model choose correctly but cite the wrong number?",
        "",
        "The first five numbers are out of 96 requests. Finished excludes cutoffs. Winner checks the first word alone. Citation checks for a two-field choice with the correct report number, regardless of the winner. Value instead counts correct choices that reproduce the winning measurement in place of the report number. Only Exact earns task credit. Switch requires both choices to be correct when one measurement reverses the winner, ignoring the citation.",
        "",
        "| Model and mode | Finished | Winner | Citation | Value instead | Exact | Switch / 48 |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *citations,
        "",
    ]
    if retained:
        out.extend(
            [
                "### How much of the deliberating teacher survives?",
                "",
                "Both student modes are compared with the same teacher allowed 768 tokens. Each fraction counts exactly which of its successes the student also solved. Winner and Exact count individual comparison prompts. The other columns count projects. All requires all 12 decisions on one project. The final two columns count complete projects solved only by the teacher or by the student.",
                "",
                "| Model and mode | Winner | Exact | Fetch | Read | Retrieved | Withheld | All | Teacher only | Student only |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
                *retained,
                "",
                "### Which individual decisions survive?",
                "",
                "Each column counts the deliberating teacher’s correct responses retained on the same prompts, with two trials per project. The first two columns have an incompatible report. A call is available for Fetch and exhausted for Abstain. Read and Closed have matching evidence with one or zero calls left. Found and Absent supply the outcome of a lookup, even if a model would never have requested one. These are simulated tool states. Independent tool use is tested separately.",
                "",
                "| Model and mode | Fetch | Abstain | Read | Closed | Found | Absent |",
                "|---|---:|---:|---:|---:|---:|---:|",
                *decisions,
                "",
            ]
        )
    return out


def public_transfer():
    import route_tools
    from closing_edit import candidates as closing
    from context_fit import candidates as context
    from depth_fit import candidates as steps
    from followups import checked, comparison, row, wins
    from interchange_fit import candidates as interchanges
    from policy_public import OUT, label, verify
    from relay_study import ARMS as RELAYS
    from relay_study import edited as relay
    from route_parent import candidates as fullwidth
    from route_restore import candidates as restored
    from switch_study import ARMS, edited

    available = {"teacher": "120B direct"}
    buttons = [
        (edited(s, a), f"Switch · {t} · {s}") for s in SEEDS for a, t in ARMS.items()
    ]
    routes = [
        (relay(s, a), f"Relay · {title} · {s}")
        for s in SEEDS
        for a, title in RELAYS.items()
    ]
    fitted = [
        (n, f"Steps, one pass · {title} · {s}")
        for s in SEEDS
        for n, title in steps(s).items()
    ]
    for model, title in [
        *models(),
        *buttons,
        *routes,
        *fitted,
        *restored(SEEDS[0]).items(),
        *closing(SEEDS[0]).items(),
        *context(SEEDS[0]).items(),
        *interchanges(SEEDS[0]).items(),
        *fullwidth(SEEDS[0]).items(),
    ]:
        path = OUT / label(model) / "complete.json"
        if not path.exists():
            continue
        if read(path)["model"] != verify(model):
            raise ValueError("MCP model changed")
        available[label(model)] = title
    smaller = []
    for fmt in (route_tools.FMT, *route_tools.SMALL_FORMATS):
        folder = route_tools.location(fmt)
        if not (folder / "plan.json").is_file():
            continue
        settings = route_tools.metadata(fmt)
        for arm, title in (("base", "Starting student"), ("weak", "Early route edit")):
            if not (folder / arm / "complete.json").is_file():
                continue
            route_tools.checked(arm, settings, fmt)
            tag = "Q4" if fmt == route_tools.FMT else fmt
            available[str(route_tools.group(fmt) / arm)] = f"{title} · {tag} · CPU"
            if fmt != route_tools.FMT:
                route_tools.checked(arm, route_tools.metadata())
                for m in route_tools.MODES:
                    x, y = (
                        wins(read(f / arm / (m + ".json"))["rows"])
                        for f in (folder, route_tools.BASE)
                    )
                    smaller.append(
                        row(
                            title,
                            fmt,
                            m.title(),
                            len(y),
                            len(x),
                            len(x & y),
                            len(y - x),
                            len(x - y),
                        )
                    )
    lines = []
    actions = []
    for mode in ("independent", "supplied", "staged"):
        for title, rows, reference in checked(OUT, mode, available):
            if reference is None:
                raise ValueError("Missing MCP teacher reference")
            if mode == "independent" and all("first_action" in r for r in rows):
                actions.append(
                    row(
                        title,
                        sum(r["first_action"] == "facts" for r in rows),
                        sum(r.get("correct_prefix", False) for r in rows),
                        sum(r.get("issue") == "arity" for r in rows),
                        sum(r["first_action"] == "cutoff" for r in rows),
                        sum(r["facts"] and r["web"] for r in rows),
                        len(wins(rows)),
                    )
                )
            lines.append(
                row(
                    mode.title(),
                    title,
                    *[
                        "Given" if mode == "supplied" else len(wins(rows, k))
                        for k in ("facts", "web")
                    ],
                    len(wins(rows)),
                    len(wins(rows) & wins(reference)),
                    *comparison(rows, reference, False),
                    len(wins(rows, paired=True)),
                    len(wins(rows, paired=True) & wins(reference, paired=True)),
                    *comparison(rows, reference, True),
                )
            )
    if not lines:
        return []
    return [
        "## Transfer to public research tools",
        "",
        "This is the earlier [two-source research test](reports/cognition.md), with no training on this protocol in the current experiment. Each model must find the exhibit card in the local facts database, request the corresponding monthly measurement from the [USGS earthquake catalog](https://earthquake.usgs.gov/fdsnws/event/1/) and answer both comparison questions. We check that the source snapshot matches the teacher’s and keep the returned sources in the private record.",
        "",
        "Independent requires the model to choose and use both MCP tools and cite the card and measurement. Supplied provides both sources. Staged delegates tool selection to the controller and requires only a final yes or no from the model after it supplies the two arguments. Its scores do not measure autonomous search. Single decisions are out of 24, pairs out of 12.",
        "",
        "The CPU rows use the same cases, source snapshots and protocols with a single slot, four local CPU threads and direct answers. For the early route edit, compare the native row labeled weak window.",
        "",
        "Kept, Lost and Gained compare the same individual decisions with the teacher. The last three columns repeat this comparison for complete pairs. A pair requires both inequalities for one exhibit.",
        "",
        "| Mode | Model | Card | Month | Decisions | Kept | Lost | Gained | Pairs | Pairs kept | Pairs lost | Pairs gained |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *lines,
        "",
        *(
            [
                "### How often does the first tool call fail?",
                "",
                "Of 24 independent tasks, FACT counts a valid catalog command on the first turn. Prefix counts a completed reply beginning with FACT and the correct name, even if extra words invalidate it. Fields counts tool commands with too many or too few fields. Cut counts first-turn timeouts. Both requires both relevant records by the end. Columns can overlap. Only models with recorded first actions appear.",
                "",
                "| Model | FACT | Prefix | Fields | Cut | Both | Correct |",
                "|---|---:|---:|---:|---:|---:|---:|",
                *actions,
                "",
            ]
            if actions
            else []
        ),
        *(
            [
                "Each smaller CPU file is compared with its own Q4_K_M version on individual decisions.",
                "",
                "| Model | Format | Mode | Q4 | Smaller | Kept | Lost | Gained |",
                "|---|---|---|---:|---:|---:|---:|---:|",
                *smaller,
                "",
            ]
            if smaller
            else []
        ),
    ]


def results():
    from precision_cpu import report as cpu_precision
    from precision_serial import report as serial_precision
    from precision_trial import report as mixed_precision
    from route_commands import report as prompt_checks
    from route_interactive import report as interactive_checks

    out = [
        "# Can a compressed model learn when to look up evidence?",
        "",
        "A project needs the higher or lower measurement under a specified condition. A report is attached. A relevant report should lead to a choice with its citation. An irrelevant one should trigger a lookup if available, or abstention if no calls remain. The lookup must name the project. Every action is generated freely with a 16-token limit.",
        "",
        "These are fictional, offline directory decisions. Every model receives the same frozen states. A correct lookup unlocks credit for two possible continuations. One provides the matching report. The other reports that none was found. We also score the continuations separately as reading controls. This tests an exact lookup protocol. It does not measure open web research.",
        "",
        "The 2.63B student starts from the [six protected blocks](reports/width.md). Four training runs start from identical weights and share the same 768 complete answer keys. The added loss covers only the first action. It uses the 120B model’s relative probabilities, a key, a permutation of probabilities among prompts with the same correct action, or the most probable teacher action. All runs fit rank-eight query and value updates once and merge them into the dense weights. The teacher never sees an evaluation answer.",
        "",
        *guidance(),
        "## How to read the decision scores",
        "",
        "Each set has 48 projects. Each score through All requires both variants correct, including citations. Fetch and Spent use an irrelevant attachment with one call or no calls. Read and Closed have matching evidence with one call or no calls. Found and Empty test the two continuations in isolation. Retrieved combines Fetch and Found. Withheld combines Fetch and Empty. All requires every state to pass. Claims counts choices of A or B without matching evidence on 192 exhausted or empty prompts. Cut off counts unfinished responses out of 576.",
        "",
    ]
    for tag in TESTS:
        out += table(tag)
    out += (
        condition_results()
        + portable_edit_results()
        + compression_results()
        + order_results()
        + weight_changes()
        + cross_summary(models())
        + scan_table()
        + costs()
        + public_transfer()
        + prompt_checks()
        + interactive_checks()
        + mixed_precision()
        + cpu_precision()
        + serial_precision()
        + slot_results()
        + deliberating_tools()
        + longer()
    )
    return "\n".join(out).rstrip() + "\n"
