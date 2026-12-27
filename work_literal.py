"""Is a supplied final digit doing the work? Intervene on explicit answer mentions."""

import math
import re

import work_path as p
from host_snapshot import fingerprint
from inquiry import write
from route_transfer import load_checked
from skills_probe import digest
from width_study import read
from work_curve import LIMIT, OUTCOMES, score

SEEDS = (896314, 896315)
READERS = ("parent", "base")
SITES = ("late attention", "early attention")
DEST = p.w.BASE / "literal.json"


def spec():
    source = read(p.DEST)
    record = p.validate(source)
    return {
        "version": 1,
        "source": source["digest"],
        "models": {k: record["spec"]["models"][k] for k in READERS},
        "panels": [digest(p.tasks(s)) for s in SEEDS],
        "prefix": p.N,
        "suffix": p.END,
        "limit": LIMIT,
        "sites": list(SITES),
    }


def locations(text, answer):
    hits = [
        v.end() - 1
        for v in re.finditer(r"(?<![0-9-])" + re.escape(answer) + r"(?=[^0-9])", text)
    ]
    other = [
        v.start()
        for v in re.finditer(answer[-1] + r"(?=[^0-9])", text)
        if v.start() not in hits
    ]
    return hits, other


def variants(tok, work, answer, mate):
    # Token positions of digits are stable even when whitespace does not round trip.
    text = tok.decode(
        work, skip_special_tokens=False, clean_up_tokenization_spaces=False
    )
    hits, other = locations(text, answer)
    if not hits:
        return None
    if answer[:-1] != mate[:-1] or answer[-1] == mate[-1]:
        raise ValueError("Wrong counterfactual number")
    (old,) = tok.encode(answer[-1], add_special_tokens=False)
    (new,) = tok.encode(mate[-1], add_special_tokens=False)
    positions = [i for i, x in enumerate(work) if x == old]
    indices = [i for i, c in enumerate(text) if c == answer[-1]]
    where = dict(zip(indices, positions, strict=True))

    def patch(sites):
        changed = work.copy()
        letters = list(text)
        for j in sites:
            changed[where[j]] = new
            letters[j] = mate[-1]
        if tok.decode(
            changed, skip_special_tokens=False, clean_up_tokenization_spaces=False
        ) != "".join(letters):
            raise ValueError("Nonlocal text intervention")
        return changed

    sham = len(other) >= len(hits)
    return (
        [work, patch(hits), patch(other[-len(hits) :]) if sham else work],
        sham,
        len(hits),
    )


def prepare(parent, seed):
    qs = p.tasks(seed)
    samples = [
        (x, y)
        for prompts, gens in p.w.generate(parent, "literal", items=qs, limit=p.N)
        for x, y in zip(prompts, gens, strict=True)
    ]
    if len(samples) != len(qs):
        raise ValueError("Missing working prefixes")
    tok = parent.tok
    rows = []
    for i, (x, y) in enumerate(samples):
        own, alt = qs[i], qs[i ^ 1]
        if len(y) != p.N:
            continue
        edit = variants(tok, y, own.answer, alt.answer)
        if edit is None:
            continue
        works, sham, n = edit
        full = [x + work + p.END for work in works]
        a, b = [tok.encode(q.answer, add_special_tokens=False) for q in (own, alt)]
        if a[:-1] != b[:-1] or not a[:-1] or a[-1] == b[-1]:
            raise ValueError("Not a single-digit pair")
        rows.append(
            (
                (i, sham, n),
                full,
                (own, alt),
                (
                    own.domain,
                    True,
                    [f + a[:-1] for f in full],
                    len(p.END) + len(a) - 1,
                    a[-1],
                    b[-1],
                ),
            )
        )
    if not rows:
        raise ValueError("No eligible working texts")
    return rows


def generate(engine, rows):
    import torch

    # No supplied digits in this test. Ask for the whole response.
    tok = engine.tok
    results = []
    for start in range(0, len(rows), 4):
        group = rows[start : start + 4]
        seqs = [s for row in group for s in row[1]]
        n = max(map(len, seqs))
        ids = torch.tensor(
            [[tok.pad_token_id] * (n - len(v)) + v for v in seqs], device="cuda"
        )
        mask = torch.tensor(
            [[0] * (n - len(v)) + [1] * len(v) for v in seqs], device="cuda"
        )
        output = engine.model.generate(
            input_ids=ids,
            attention_mask=mask,
            max_new_tokens=LIMIT,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
        flat = output[:, n:].tolist()
        for j, entry in enumerate(group):
            cells = []
            for ids in flat[3 * j : 3 * j + 3]:
                done = tok.eos_token_id in ids
                text = (
                    tok.decode(ids[: ids.index(tok.eos_token_id)]).strip()
                    if done
                    else ""
                )
                cells.append(score(text, done, *entry[2]))
            results.append(cells)
    return results


def examine(engine, rows):
    import torch

    responses = generate(engine, rows)
    result = []
    for batch in p.batches([entry[3] for entry in rows], engine.tok.pad_token_id):
        original = p.margins(engine, batch)
        shifts = []
        for site in SITES:
            with p.exchange(engine, batch, site):
                changed = p.margins(engine, batch)
            if not torch.equal(original[:, 1:], changed[:, 1:]):
                raise ValueError("Control paths touched")
            shifts.append(original[:, 0] - changed[:, 0])
        if not torch.equal(original, p.margins(engine, batch)):
            raise ValueError("Rollback failed")
        result.extend(torch.cat([original, torch.stack(shifts, dim=1)], dim=1).tolist())
    return [
        {"responses": a, "margins": b} for a, b in zip(responses, result, strict=True)
    ]


def checked(record):
    data = record["data"]
    if (
        record["spec"] != spec()
        or record["digest"] != digest(data)
        or len(data) != len(SEEDS)
    ):
        raise ValueError("Changed literal trial")
    for panel in data:
        ids = [i for i, flag, count in panel["selected"]]
        if (
            not ids
            or sorted(set(ids)) != ids
            or ids[0] < 0
            or ids[-1] >= 48
            or any(
                type(flag) is not bool or not 0 < n <= p.N
                for i, flag, n in panel["selected"]
            )
        ):
            raise ValueError("Invalid eligibility")
        for reader in READERS:
            for row, (_, eligible, _) in zip(
                panel[reader], panel["selected"], strict=True
            ):
                margins = row["margins"]
                a, b, c = row["responses"]
                if (
                    not {a, b, c} <= set(OUTCOMES)
                    or len(margins) != 5
                    or not all(map(math.isfinite, margins))
                    or (not eligible and (a != c or margins[0] != margins[2]))
                ):
                    raise ValueError("Unmatched diagnostics")
    return data


def run():
    import torch

    study = spec()
    data = [{} for _ in SEEDS]
    with torch.inference_mode():
        for reader in READERS:
            engine, fp = load_checked(p.MODELS[reader])
            if fp != study["models"][reader]:
                raise ValueError("Changed reference")
            if reader == "parent":
                panels = [prepare(engine, s) for s in SEEDS]
            for trial, rows in zip(data, panels, strict=True):
                trial["selected"] = [list(x[0]) for x in rows]
                trial[reader] = examine(engine, rows)
                print(reader, len(rows), flush=True)
            if fingerprint(engine.model) != fp:
                raise ValueError("Changed reader")
            del engine
    record = {"spec": study, "digest": digest(data), "data": data}
    checked(record)
    write(DEST, record)
    checked(read(DEST))


def job():
    from campaign import Work

    return Work("work-literal", DEST, ("./torch-run", "work_literal.py"), (p.DEST,))


if __name__ == "__main__":
    run()
