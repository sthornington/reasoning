"""Match the paired token choice to complete responses from deployed scale edits."""

import capacity_starts as replay
import channel_vote as vote
from followups import row
from width_study import read


def paired(exact):
    if len(exact) != 60 or any(type(x) is not bool for x in exact):
        raise ValueError("Expected sixty free responses")
    return {
        j for j, (a, b) in enumerate(vote.decisions.indices()) if exact[a] and exact[b]
    }


def compare(margins, correct, answers, targets):
    if not len(margins) == len(answers) == len(targets) == 60:
        raise ValueError("Expected matching inputs")
    full = paired(correct)
    choice = vote.pairs(margins)
    commands = set(range(6, 18))
    verbs = set()
    for i in commands:
        a, b = vote.decisions.indices()[i]
        if [targets[j]["gold"].split()[0] for j in (a, b)] != ["FACT", "WEB"]:
            raise ValueError("Changed command ordering")
        if all(
            answers[j][2]
            and answers[j][0].split()[:1] == [targets[j]["gold"].split()[0]]
            for j in (a, b)
        ):
            verbs.add(i)
    if not full & commands <= verbs:
        raise ValueError("An exact command must include the correct verb")
    return [
        len(choice),
        len(full),
        len(choice & full),
        len(choice - full),
        len(full - choice),
        len(commands & choice),
        len(verbs),
        len(verbs & choice),
        len(commands & full),
        len(commands & full & choice),
    ]


def compare_actions(data, replayed, original):
    if len(replayed) != len(original) or len(data) < len(original):
        raise ValueError("Missing action")
    counts = [0, 0, 0, 0]
    for (text, n, done), doc, (_, _, same) in zip(
        data[: len(original)], original, replayed, strict=True
    ):
        kind, key = replay.g.e.parse(text, done, replay.g.book)
        old, argument, length = doc["actions"][0]
        index = 3 if kind != old else 2 if key != argument else 1 if n != length else 0
        if same != (index == 0):
            raise ValueError("Mismatch in first-action verification")
        counts[index] += 1
    return counts


def report():
    rows = []
    for n in vote.slots.SIZES:
        if not vote.done(n).exists():
            continue
        scores = vote.checked(n)["margins"]
        for k in [vote.sources(n)[0], *[vote.key(n, v) for v in vote.METHODS]]:
            if not replay.marker(k).exists():
                continue
            records, exact = replay.checked(k)
            doc = read(replay.marker(k))
            if replay.digest([tuple(v) for v in doc["data"]]) != doc["digest"]:
                raise ValueError("Replay changed during report")
            counts = compare(
                scores[k], exact[1], doc["data"][-60:], replay.lessons.examples()[1]
            )
            _, previous = replay.c.checked(k, "direct")
            changes = compare_actions(doc["data"], records, previous["second"]["rows"])
            verdicts = sum(
                replay.g.e.parse(text, done, replay.g.book)[0] == "answer"
                for text, _, done in doc["data"][-48:-24]
            )
            rows.append(row(vote.m.ALL[k], *counts, verdicts, *changes))
    if not rows:
        return []
    return [
        "### Do the teacher token choices survive a free reply?",
        "",
        "The [matched replay](ACTIVATIONS.md#which-teacher-choices-survive-a-free-reply) compares the same 30 pairs. Token uses the first differing answer token against one rival. Full requires both complete replies to match the reference at 24 tokens each without any answer prefix. The next five command columns restrict the test to the twelve database and web pairs. Verbs requires both replies to finish with the correct first word, even if their arguments are wrong. Verdicts counts individual commands that instead received a parsed answer. Repeated counts identical first parsed actions on the separate catalog, including length. The other three columns classify changes in length alone, parsed argument, or action type. Different malformed strings that the parser treated identically can still match.",
        "",
        "| File | Token | Full | Both | Token only | Full only | Command token | Verbs | Verbs and token | Full commands | Full commands and token | Verdicts /24 | Repeated /144 | Length | Argument | Type |",
        "|---|" + "---:|" * 15,
        *rows,
        "",
    ]
