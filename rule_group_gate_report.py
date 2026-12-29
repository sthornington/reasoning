"""Report paired losses for fixed-size layer choices on a separate sample."""

import rule_group_gate as gate
from followups import row
from width_study import read


def effects(data, sites):
    base = data["check"]["base"]
    now = base
    for i in sites:
        for mode in gate.METHODS[:2]:
            proposed = data["check"]["effects"][str(i)][mode]
            applied = i in data["choices"][mode]
            before = now if mode == "joint" else base
            initial = gate.f.g.paired(before)
            after = gate.f.g.paired(proposed)
            yield row(
                mode,
                i,
                int(applied),
                len(initial),
                len(after),
                len(after - initial),
                len(initial - after),
                int(gate.improves(before, proposed)),
            )
            if applied and mode == "joint":
                now = proposed


def results(study, data, original):
    paired = gate.f.g.paired
    proposed = original["files"][study.alternative]
    _, _, _, sites = gate.endpoints(study, original)
    names = {(): study.PARENT, tuple(sorted(sites)): study.alternative}
    for stage in gate.m.STAGES:
        before = data[stage]["base"]
        prior = paired(before)
        for name, idx, answers in [
            (study.PARENT, [], before),
            (study.alternative, sorted(sites), proposed["tests"][stage]),
            *(
                (arm, data["choices"][kind], data["files"][arm]["tests"][stage])
                for arm, kind in zip(study.ARMS, gate.METHODS, strict=True)
            ),
        ]:
            hits = paired(answers)
            unique = names.setdefault(tuple(idx), name)
            yield row(
                stage,
                name,
                unique,
                len(idx),
                *(sum(k == task for k, _ in hits) for task in gate.f.g.TASKS),
                len(hits),
                len(hits & prior),
                len(hits - prior),
                len(prior - hits),
            )


def report(study):
    if not study.DONE.is_file():
        return []
    data = study.records()
    source = read(study.source.DONE)["data"]
    _, _, _, sites = gate.endpoints(study, source)
    first = data["files"][study.ARMS[0]]
    return [
        f"### Which layer replacements in {study.PARENT} survived a change of questions?",
        "",
        f"The [selection rule](ACTIVATIONS.md#can-we-keep-a-layer-change-only-when-both-decisions-survive) tested {len(sites)} layers. Each file has {first['parameters']:,} parameters and {first['bytes']:,} bytes including its adapter. All three reloaded files reproduced the assembled scores. Both original and wider weights passed rollback checks.",
        "",
        "Joint measures a change with all accepted downstream changes in place. Isolated measures each against the original model and combines the accepted changes afterwards. Shuffle takes as many changes as Joint at seeded locations. Identical selections share a label under Unique. Passes require both members of the pair, including the later calls and the final answer. Correct prefixes are supplied. Kept, gained and lost refer to the original cut on that split.",
        "",
        "| Split | Method | Unique | Changed layers | Products /16 | Tools /24 | Logic /4 | Riddles /4 | Arithmetic /4 | Ordering /4 | Total /56 | Kept | Gained | Lost |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *results(study, data, source),
        "",
        "Selected marks a change accepted on the selection split. The remaining columns measure that proposal on the separate check split, following only the frozen choices. Pass marks whether the same proposal would meet the rule on these new examples. A proposal can pass on a tied pair count if its component score improves.",
        "",
        "| Test | Layer | Selected | Before | Proposed | Gained | Lost | Pass |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        *effects(data, sites),
        "",
    ]
