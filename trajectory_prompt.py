"""Cross problem wording, system guidance and the work boundary on identical inputs."""

import argparse
import math
import random
import re

import trajectory_cut as t
from binding_portable import checksum
from followups import row
from inquiry import write
from skills_probe import digest
from width_study import read

SEED = 542799
WORDING = ("Familiar", "Alternate")
ADVICE = ("Short", "Guided")
STAGE = ("Open", "Closed")
TOKEN_ID = "ef7889e5e5b717c28b9ecd5a410304352ee2cd4258904b98b9e6aa5b980b26b6"


def marker(n):
    return t.marker(n).with_name(f"prompt-{n}.json")


def rewrite(kind, q):
    if kind == "balance":
        return re.sub(
            r"Start with (\d+) packs of (\d+) tickets each. Remove these amounts in turn:",
            r"A box held \1 trays, each containing \2 screws. Earlier withdrawals were",
            q,
        )
    if kind == "order":
        return (
            q.replace("shorter", "slower")
            .replace("taller", "faster")
            .replace("tallest", "fastest")
        )
    if kind == "grid":
        return q.replace("Move a marker", "Trace the drone's route")
    if kind == "evidence":
        return q.replace("cold", "wet").replace("warm", "dry")
    raise ValueError("Unknown skill")


def panel():
    import paired_stream as p
    import stream_balance as bal
    import work_repeat

    earlier = {q for group in p.panels() for pair in group for q, _, _ in pair}
    earlier.update(
        x.prompt for x in (*bal.fresh(), *p.s.live.fresh(), *work_repeat.panel()[0])
    )
    rows = []
    for i, level in enumerate((4, 6)):
        pool = p.s.lessons.cases(SEED + i, level)
        for j, kind in enumerate(p.s.lessons.KINDS):
            for pair in pool[32 * j : 32 * j + 4]:
                for q, _, a in pair:
                    other = rewrite(kind, q)
                    if re.findall(r"\d+", q) != re.findall(r"\d+", other) or q == other:
                        raise ValueError("Changed quantities or missing transformation")
                    rows.append((q, other, a))
    if len(rows) != 64 or len({s for q in rows for s in q[:2]} - earlier) != 128:
        raise ValueError("Duplicated or previously used example")
    if any(a[2] == b[2] for a, b in zip(rows[::2], rows[1::2], strict=True)):
        raise ValueError("Answer did not change")
    return rows


def tokens(tok):
    import paired_stream as p

    rows = panel()
    data = p.s.live.pr.tokenize(
        tok, [(p.s.lessons.DIRECT, q[i]) for i in (0, 1) for q in rows]
    )
    seqs = [data["direct"], [x + [35, 6566, 1058] for x in data["deliberating"]]]
    if digest(seqs) != TOKEN_ID:
        raise ValueError("Token mismatch " + digest(seqs))
    return seqs


def batch(seqs, pad, device):
    import torch

    if len(seqs) != 128 or any(x[-4:] != [34, 35, 6566, 1058] for x in seqs):
        raise ValueError("Different response boundary")
    ids = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(v, device=device) for v in seqs],
        batch_first=True,
        padding_value=pad,
    )
    pos = ids.new_tensor([len(v) - offset for offset in (4, 1) for v in seqs])
    return ids, (torch.arange(len(seqs), device=device).repeat(2), pos)


def config(n):
    return {
        "version": 1,
        "tokens": TOKEN_ID,
        "seed": SEED,
        "panel": digest(panel()),
        "reference": t.spec(n)["parent"],
        "cut": digest(read(t.marker(n))),
    }


def split(states):
    if not states or any(len(x) != 256 for x in states):
        raise ValueError("Wrong number of positions")
    return {
        w + " " + s: [x[j * 128 + i * 64 : j * 128 + i * 64 + 64] for x in states]
        for j, s in enumerate(STAGE)
        for i, w in enumerate(WORDING)
    }


def measure(engine, batches):
    result = {}
    for guide, payload in zip(ADVICE, batches, strict=True):
        groups = split(t.capture(engine, payload)[0])
        result.update({guide + " " + k: v for k, v in groups.items()})
    return result


def run(n):
    import torch

    import card_focus

    torch.set_num_threads(2)
    cfg = config(n)
    outputs = {}
    with torch.no_grad(), card_focus.deployed(t.b.SOURCE) as (engine, g):
        batches = [
            batch(ids, engine.tok.pad_token_id, "cuda") for ids in tokens(engine.tok)
        ]
        expected = measure(engine, batches)
        for k in t.keys(n):
            info = t.checked(k)
            file = t.path(k)
            if checksum(file) != info["sha256"]:
                raise ValueError("Changed deployment")
            book = {v.name: v for v in g.GGUFReader(str(file)).tensors}
            with t.rollback(engine) as original:
                for i, layer in enumerate(t.core.layers_of(engine)):
                    mats = tuple(
                        card_focus.base.tensors.decode(book[name], "cuda")
                        for name in t.b.f.o.names(i)
                    )
                    target = t.gather(original[i], info["drop"][i], t.b.BLOCK)
                    if not all(
                        torch.equal(a, c) for a, c in zip(mats, target, strict=True)
                    ):
                        raise ValueError("Different physical selection")
                    t.core.assign(layer, mats)
                values = measure(engine, batches)
                outputs[k] = {
                    s: t.paired_energy(x, expected[s]) for s, x in values.items()
                }
                del values
            if checksum(file) != info["sha256"]:
                raise ValueError("Deployment changed during test")
            print(k, "measured", len(outputs[k]), flush=True)
        replay = measure(engine, batches)
        for name, reference in expected.items():
            if not all(
                torch.equal(x, y) for x, y in zip(replay[name], reference, strict=True)
            ):
                raise ValueError("Failed prompt rollback")
    if cfg != config(n):
        raise ValueError("Changed source")
    validate(outputs, n)
    write(marker(n), {"config": cfg, "results": outputs, "digest": digest(outputs)})
    checked(n)


def validate(results, n):
    slots = {f"{a} {w} {s}" for a in ADVICE for w in WORDING for s in STAGE}
    if set(results) != set(t.keys(n)):
        raise ValueError("Missing physical cut")
    for cells in results.values():
        if set(cells) != slots:
            raise ValueError("Missing prompt condition")
        for name, (loss, energy) in cells.items():
            if (
                len(loss) != 32
                or len(energy) != 32
                or energy != results[t.keys(n)[0]][name][1]
                or not all(math.isfinite(x) and x >= 0 for x in loss + energy)
                or min(energy) <= 0
            ):
                raise ValueError("Changed reference or broken pair")


def checked(n):
    doc = read(marker(n))
    results = doc["results"]
    if config(n) != doc["config"] or digest(results) != doc["digest"]:
        raise ValueError("Changed comparison")
    validate(results, n)
    return results


def job(n):
    from campaign import Work

    return Work(
        f"trajectory-prompt-{n}",
        marker(n),
        ("./torch-run", "trajectory_prompt.py", str(n)),
        (t.marker(n),),
    )


def factor_effects(reference, matched, *, shared=False):
    """Compare effects within each pair while preserving all eight measurements."""
    cells = [(a, w, s) for a in ADVICE for w in WORDING for s in STAGE]
    values = []
    for cell in cells:
        name = " ".join(cell)
        x, e = reference[name]
        y, d = matched[name]
        if (
            e != d
            or len(e) != 32
            or min(e) <= 0
            or len(x) != len(y)
            or len(x) != len(e)
        ):
            raise ValueError("Unmatched factorial trial")
        values.append((x, y, e))

    if shared:
        pooled = [sum(e[i] for _, _, e in values) / len(values) for i in range(32)]
        values = [(x, y, pooled) for x, y, _ in values]

    def contrasts(ids):
        benefits = [
            (math.sqrt(sum(x[i] for i in ids)) - math.sqrt(sum(y[i] for i in ids)))
            / math.sqrt(sum(e[i] for i in ids))
            for x, y, e in values
        ]
        return [
            sum(v if i & bit else -v for i, v in enumerate(benefits)) / 4
            for bit in (1, 2, 4)
        ]

    rng = random.Random(549217)
    draws = [
        contrasts([i // 4 * 4 + rng.randrange(4) for i in range(32)])
        for _ in range(2000)
    ]
    out = []
    for point, samples in zip(
        contrasts(range(32)), zip(*draws, strict=True), strict=True
    ):
        ordered = sorted(samples)
        out.append((point, ordered[49], ordered[1949]))
    return out


def report():
    rows = []
    differences = []
    for n, width in t.WIDTHS.items():
        if not marker(n).is_file():
            continue
        results = checked(n)
        match, *controls = t.keys(n)
        for other in controls:
            for label, (point, lo, hi), (same, left, right) in zip(
                ("Closed minus open", "Alternate minus familiar", "Guided minus short"),
                factor_effects(results[other], results[match]),
                factor_effects(results[other], results[match], shared=True),
                strict=True,
            ):
                differences.append(
                    row(
                        width,
                        t.METHODS[t.role(other)[1]],
                        label,
                        f"{point:+.4f}",
                        f"{lo:+.4f} to {hi:+.4f}",
                        f"{same:+.4f}",
                        f"{left:+.4f} to {right:+.4f}",
                    )
                )
        for guide in ADVICE:
            for word in WORDING:
                for phase in STAGE:
                    key = f"{guide} {word} {phase}"
                    values = []
                    for other in controls:
                        count, net, lo, hi = t.contrast(
                            results[other][key], results[match][key]
                        )
                        values.extend([count, f"{net:+.4f}", f"{lo:+.4f} to {hi:+.4f}"])
                    rows.append(row(width, guide, word, phase, *values))
    if not rows:
        return []
    return [
        "### Does the prompt change which removal works best?",
        "",
        "Use [the same 32 fresh pairs](ACTIVATIONS.md#which-prompt-change-reverses-the-effect-of-matching) for every row. Guided adds the reasoning instructions. Alternate changes wording while retaining the problem and answer. Open samples the start of work. Closed samples the response boundary after empty work. Count pairs with less change error under matching. Positive reductions favor the matched cut relative to the indicated alternative. Intervals use 2,000 paired resamples within skill and difficulty. All measurements precede any generated answer.",
        "",
        "| Width | Instructions | Wording | Position | Better vs local /32 | Reduction | Interval | Better vs rotated /32 | Reduction | Interval |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "The following comparisons average the change in the matched method’s advantage over the four combinations of the other two factors. A negative value means the first condition in the difference was less favorable to matching. Each of 2,000 resamples uses the same pairs in all eight cells. These comparisons are exploratory at 2.69B. Each position has its own intact response norm, so the size of the effect depends on that normalization.",
        "",
        "The last two columns repeat each comparison with a shared denominator. Each pair contributes its average squared intact response across the eight cells. The square root of their sum sets the common scale. All intervals are descriptive.",
        "",
        "| Width | Reference | Difference | Change in advantage | 95% interval | Shared scale | 95% interval |",
        "|---|---|---|---:|---:|---:|---:|",
        *differences,
        "",
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("width", type=int, choices=t.WIDTHS)
    run(parser.parse_args().width)
