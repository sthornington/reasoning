"""Separate the effects of template instructions, an answer slot and prior work."""

from statistics import mean

import dense_answer_boundary as b
import dense_thought_report as teacher
from followups import row
from skills_probe import digest

h = b.v.h


def outcomes(items, rows, mode):
    if not items or len(items) != len(rows):
        raise ValueError("Unpaired decisions")
    strict = set()
    diagnostic = set()
    for i, (q, r) in enumerate(zip(items, rows, strict=True)):
        kind, ans, _, done = r[mode]
        if done and ans == ("YES" if q.yes else "NO"):
            diagnostic.add(i)
            if kind == "strict":
                strict.add(i)
    return strict, diagnostic


def report():
    if not b.marker(b.v.SMALL, b.NATIVE).exists():
        return []
    items = h.c.cases()
    cfg = h.config()
    refs = {}
    for name, batch in items.items():
        d = h.checked(cfg, name)
        if d["prompts"] != digest([q.prompt for q in batch]):
            raise ValueError("Unpaired inputs")
        refs[name] = teacher.correct(batch, d["rows"])
    summary = []
    changes = []
    domains = []
    paired = []
    for k in b.audit.ORDER:
        for setting in (b.NATIVE, b.PLAIN):
            if not b.marker(k, setting).exists():
                continue
            doc = b.checked(k, setting)
            for j, name in enumerate(h.c.NEW):
                batch = items[name]
                rows = doc["rows"][j * len(batch) : (j + 1) * len(batch)]
                hit = {}
                for mode in b.MODES:
                    strict, diagnostic = outcomes(batch, rows, mode)
                    hit[mode] = strict
                    summary.append(
                        row(
                            k,
                            setting,
                            name,
                            mode,
                            sum(z[mode][0] == "strict" for z in rows),
                            len(strict),
                            len(diagnostic),
                            sum(not z[mode][3] for z in rows),
                            sum(z[mode][0] == "no-close" for z in rows),
                            len(teacher.groups(strict, range(len(batch)))),
                            len(refs[name] - strict),
                            f"{mean(z[mode][2] for z in rows):.1f}",
                        )
                    )
                    domains.append(
                        row(
                            k,
                            setting,
                            name,
                            mode,
                            *(
                                sum(batch[i].domain == domain for i in strict)
                                for domain in h.t.c.DOMAINS
                            ),
                        )
                    )
                treated = hit[b.RESERVED]
                for label in ("Valid in both", "Other"):
                    ix = {
                        i
                        for i, rec in enumerate(rows)
                        if all(
                            rec[mode][0] == "strict" for mode in (b.EMPTY, b.RESERVED)
                        )
                        == (label == "Valid in both")
                    }
                    before = hit[b.EMPTY] & ix
                    after = treated & ix
                    paired.append(
                        row(
                            k,
                            setting,
                            name,
                            label,
                            len(ix),
                            len(before),
                            len(after),
                            len(after - before),
                            len(before - after),
                        )
                    )
                changes.append(
                    row(
                        k,
                        setting,
                        name,
                        *(
                            sum(z["state"] == state for z in rows)
                            for state in ("closed", "early", "limit")
                        ),
                        len(treated - hit[b.FREE]),
                        len(hit[b.FREE] - treated),
                        len(treated - hit[b.EMPTY]),
                        len(hit[b.EMPTY] - treated),
                    )
                )
    return [
        "### Did template instructions or a reserved answer period help?",
        "",
        "In this [paired test](ACTIVATIONS.md#can-instructions-and-a-reserved-answer-period-recover-the-missing-replies), Same uses the teacher's instructions. Template adds the student's own formatting instructions. Ordinary allows unassisted generation. Immediate supplies the answer prefix before any work. Reserved supplies it after work if needed. Each row covers 128 questions. Valid requires a finished uppercase YES or NO. Diagnostic also accepts the previously registered case and format variants. Missed counts teacher wins lost under strict scoring.",
        "",
        "| File | Setup | Wording | Mode | Valid | Correct | Diagnostic | Timeouts | No close | Groups | Missed | Mean tokens |",
        "|---|---|---|---|" + "---:|" * 8,
        *summary,
        "",
        "Closed counts work sections that ended without assistance by token 741. Early counts generations that ended before closing. Limit counts those still working at the cutoff. Gains and losses compare Reserved with the indicated alternative on each question.",
        "",
        "| File | Setup | Wording | Closed | Early | Limit | Gained vs ordinary | Lost vs ordinary | Gained vs immediate | Lost vs immediate |",
        "|---|---|---|" + "---:|" * 7,
        *changes,
        "",
        "These subsets are defined after generation. They separate changes among comparable final choices from losses involving at least one invalid response. They cannot establish the effect of prior work on all questions.",
        "",
        "| File | Setup | Wording | Subset | N | Immediate | Reserved | Gained | Lost |",
        "|---|---|---|---|" + "---:|" * 5,
        *paired,
        "",
        "| File | Setup | Wording | Mode | Arithmetic /32 | Logic /32 | Evidence /32 | Lookup /32 |",
        "|---|---|---|---|" + "---:|" * 4,
        *domains,
        "",
    ]
