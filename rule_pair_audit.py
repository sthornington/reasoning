"""Check reuse of catalog prompts and tool targets in the paired adapter study."""

import rule_pair_distill as p
import rule_transfer_pairs as pairs
import rule_transfer_work as work
from route_revision import report_identifiers
from rule_joint_report import categories
from width_study import read

t, e = work.trial, pairs.e


def prompts(panels, doc, limit):
    """Render every decision actually made, including wrong and repeated calls."""
    for label, bench, (questions, book, cat) in zip(
        ("first", "second"), (pairs.g.t.task, pairs.g), panels, strict=True
    ):
        for q, rec in zip(questions, doc[label]["rows"], strict=True):
            if rec["uid"] != q["uid"]:
                raise ValueError("Unmatched question")
            e.score(q, rec["actions"], cat, limit, book)
            history = []
            for kind, key, _ in rec["actions"]:
                yield len(history), bench.render(q, history, cat, book)
                history.append((kind, key))


def targets(panels):
    """Include the complete efficient route whether or not any model took it."""
    correct = {"facts": set(), "web": set(), "answer": set()}
    follow = set()
    for bench, (questions, book, cat) in zip(
        (pairs.g.t.task, pairs.g), panels, strict=True
    ):
        for q in questions:
            history = []
            for kind in e.NEEDS[q["need"]]:
                key = e.keys(q)[kind]
                correct[kind].add(key)
                history.append((kind, key))
                follow.add(bench.render(q, history, cat, book))
            value = cat[q["month"]]["magnitude"]
            correct["answer"].add((e.target(q, cat), q["card"], float(value)))
    return follow, correct


def lesson_sets(tok, train):
    inputs = set()
    seen = {"facts": set(), "web": set(), "answer": set()}
    for tools, puzzles in train:
        for prefix, _ in tools + puzzles:
            inputs.add(tuple(prefix))
        for _, gold in tools:
            raw = tok.decode(gold[:-1]).strip()
            verb, rest = raw.split(maxsplit=1)
            if verb in ("YES", "NO"):
                card, value = rest.split()
                seen["answer"].add((verb, card, float(value)))
            else:
                seen[{"FACT": "facts", "WEB": "web"}[verb]].add(rest)
    return inputs, seen


def retention():
    """Compare direct students with both teacher budgets on identical decisions."""
    panels = pairs.errors.panels("direct")
    short, long = "direct", work.work.MODE
    rows = {}
    models = ("during", "half-high", p.PARENT, *p.ARMS, *t.spaces.ARMS)
    with report_identifiers():
        for arm in (long, short, *models):
            if arm in (long, short):
                scores = work.work.target(arm)
                doc = pairs.teacher(arm)
            else:
                scores = t.checked(arm, short)[0]
                doc = read(t.marker(arm, short))["data"]
            expected = categories(short, scores)
            limit = 768 if arm == long else 24
            _, complete = pairs.audit(doc, panels, limit, expected)
            rows[arm] = {key: (expected[key][1], complete[key]) for key in pairs.FIELDS}
    for key in pairs.FIELDS:
        print(key, "solved pairs short-kept long-kept long-pairs-kept")
        for arm, fields in rows.items():
            solved, both = fields[key]
            print(
                arm,
                len(solved),
                len(both),
                len(solved & rows[short][key][0]),
                len(solved & rows[long][key][0]),
                len(both & rows[long][key][1]),
            )


def audit(tok):
    train, _ = p.anchor.material(True)
    refit, _ = p.schedule(train)
    rebuilt = p.anchor.fit.opening.encode(tok)
    if [step[0] for step in train] != [step[0] for step in rebuilt]:
        raise ValueError("Tool lessons changed under current tokenizer")
    panels = pairs.errors.panels("direct")
    required, correct = targets(panels)
    initial, follow = set(), set()
    with report_identifiers():
        for arm in (p.PARENT, *p.ARMS, "direct", work.work.MODE):
            teacher = arm in ("direct", work.work.MODE)
            if teacher:
                work.work.target(arm)
                doc = pairs.teacher(arm)
            else:
                t.checked(arm, "direct")
                doc = read(t.marker(arm, "direct"))["data"]
            n = 0
            for depth, request in prompts(
                panels, doc, 768 if arm == work.work.MODE else 24
            ):
                (follow if depth else initial).add(request)
                n += int(depth == 0)
            if n != 240 or len(initial) != n:
                raise ValueError("Changed initial prompts")
    # Replay all histories in the direct student's token format.
    groups = {}
    for name, requests in (
        ("initial", initial),
        ("observed", follow),
        ("ideal", required),
    ):
        prefixes = e.pr.tokenize(tok, sorted(requests))["direct"]
        groups[name] = {tuple(tokens) for tokens in prefixes}
        if len(groups[name]) != len(requests):
            raise ValueError("Prompt collision")
    for name, lessons in (("refit", refit), ("wider", train)):
        inputs, seen = lesson_sets(tok, lessons)
        print(name, "unique inputs", len(inputs))
        for key, group in groups.items():
            print(key, "prompt matches", len(group & inputs), "of", len(group))
        for key, group in correct.items():
            print(key, "target matches", len(group & seen[key]), "of", len(group))


if __name__ == "__main__":
    from transformers import AutoTokenizer

    import live_reserve as live

    tokenizer = AutoTokenizer.from_pretrained(
        live.LAB / live.STUDENTS["core"] / "model",
        local_files_only=True,
        fix_mistral_regex=True,
    )
    audit(tokenizer)
    retention()
