"""Estimate how many actual block choices and task changes persist across teachers."""

import block_trade as z
from followups import row
from width_study import read

t = z.t


def proposals(first, second, n):
    def by_layer(moves):
        book = {i: (old, new) for _, i, old, new in moves}
        if len(book) != len(moves):
            raise ValueError("Repeated proposal layer")
        return book

    a, b = map(by_layer, (first, second))
    common = set(a) & set(b)
    count = len(common)
    return (
        count,
        sum(a[i][0] == b[i][0] for i in common),
        sum(a[i][1] == b[i][1] for i in common),
        sum(a[i] == b[i] for i in common),
        count / (n * (z.b.COUNT - 1 - n)),
    )


def endpoints(base, a, b, n, count=z.b.COUNT):
    actual = [0, 0]
    expected = [0.0, 0.0]
    totals = [0, 0]
    for before, left, right in zip(base, a, b, strict=True):
        for v in (before, left, right):
            if (
                len(v) != count - n
                or v != sorted(set(v))
                or v[0] < 0
                or v[-1] != count - 1
            ):
                raise ValueError("Mismatched packed groups")
        start, x, y = map(set, (before, left, right))
        for i, v in enumerate((x, y)):
            totals[i] += len(v - start)
        for j, (s, r, size) in enumerate(
            ((x - start, y - start, n), (start - x, start - y, count - 1 - n))
        ):
            actual[j] += len(s & r)
            expected[j] += len(s) * len(r) / size
    return (*totals, actual[0], expected[0], actual[1], expected[1])


def common(reference, base, first, second):
    def switches(x, y):
        return (y - x) & reference, (x - y) & reference

    a, b = first
    u, v = second
    plus, minus = switches(base, a)
    p, m = switches(base, u)
    gain, loss = switches(b, a)
    good, bad = switches(v, u)
    return [
        len(reference),
        len(reference & base),
        len(plus & p),
        len(minus & m),
        len(gain & good),
        len(loss & bad),
        len((gain & bad) | (loss & good)),
    ]


def behavior(n, *, keys=z.keys, arguments=False):
    import gate_trial as g
    import writer_unaided as u

    arms = [z.w.pg.base(n), *keys(n, "14B"), *keys(n, "8B")]

    def compare(label, book):
        return [
            row(
                t.WIDTHS[n],
                label,
                key,
                *common(
                    v,
                    book[arms[0]][key],
                    [book[k][key] for k in arms[1:3]],
                    [book[k][key] for k in arms[3:]],
                ),
            )
            for key, v in book["teacher"].items()
        ]

    table = []
    for panel, bench in u.PANELS.items():
        if all(bench.marker(k).exists() for k in arms):
            table += compare(
                panel.capitalize(),
                {
                    k: u.unpack(u.summary(read(bench.marker(k)), bench.spec(k), panel))
                    for k in ("teacher", *arms)
                },
            )
    for mode in ("direct", "deliberating"):
        if all(g.marker(k, mode).exists() for k in arms):
            book = {}
            for k in ("teacher", *arms):
                stats = g.checked(k, mode)[0]
                book[k] = {s: stats[s] for s in ("minimal", "reading", "pairs")}
                if arguments:
                    for tag in ("card", "mismatch"):
                        book[k][tag] = {
                            item for item in stats["first"] if item[1] == tag
                        }
            table += compare(f"Tools {g.t.MODE[mode]}", book)
    return table


def compare_searches(search, guides, *, arguments=False):
    offers = []
    final = []
    tasks = []
    for n, title in t.WIDTHS.items():
        if not all(search.marker(n, k).exists() for k in guides):
            continue
        first = []
        results = []
        for k in ("14B", "8B"):
            doc = read(search.marker(n, k))
            files = search.verify(n, k, doc, search.config(n, k))
            first.append(doc["data"]["history"][0][0]["moves"])
            results.append(files[search.keys(n, k)[0]]["drop"])
        count, out, incoming, same, ref = proposals(*first, n)
        offers.append(row(title, count, out, incoming, same, f"{ref:.3f}"))
        a, b, old, eo, new, en = endpoints(files[z.w.pg.base(n)]["drop"], *results, n)
        final.append(row(title, a, b, old, f"{eo:.2f}", new, f"{en:.2f}"))
        tasks += behavior(n, keys=search.keys, arguments=arguments)
    return offers, final, tasks


def report():
    offers, final, tasks = compare_searches(z, z.TEACHERS)
    if not final:
        return []
    lines = [
        "### Do two training teachers select the same individual blocks?",
        "",
        "The [first eight exchanges](ACTIVATIONS.md#do-two-training-teachers-select-the-same-individual-blocks) were proposed at the identical binary mask using 14B or 8B supervision. A full match requires the same layer and the same two blocks. The expected count assumes independent uniform block choices conditional on the overlapping layers.",
        "",
        "| Width | Shared layers | Same removal | Same restoration | Full match | Expected |",
        "|---|---:|---:|---:|---:|---:|",
        *offers,
        "",
        "We trace the net blocks in the exported gradient files relative to the same local cut. Conditional expectations fix how many blocks were exchanged at each layer and sample the available blocks independently. These describe overlap and do not measure reasoning.",
        "",
        "| Width | Net 14B | Net 8B | Shared removals | Expected | Shared restorations | Expected |",
        "|---|---:|---:|---:|---:|---:|---:|",
        *final,
        "",
    ]
    if tasks:
        lines += [
            "Gains and losses require the very same 120B success to change twice. The first comparison uses the shared local cut. The second compares each gradient file with its own random control. Opposite means a gain under one training teacher and a loss under the other relative to their respective controls.",
            "",
            "| Width | Panel | Task | Reference | Local kept | Gained vs local | Lost vs local | Gained vs controls | Lost vs controls | Opposite |",
            "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
            *tasks,
            "",
        ]
    return lines
