"""Re-evaluate the identical paired reasoning panel and games on standalone GGUF files."""

import argparse
import itertools
import time

from binding_portable import BINS, SMALL_FORMATS, buffers, checksum, recipe
from cognition import DIRECT, game_prompt
from compact_transfer import model as compact
from evaluate_gguf import check_template
from infer import path_for
from inquiry import write
from mac_core import server
from reasoning_guard import (
    BATCH,
    MODES,
    ROOT,
    evaluate,
    layouts,
    metadata,
    questions,
    validate,
)
from skills_probe import LAB, digest
from width_study import SEEDS, read

BASE = ROOT / "standalone"
TOKENS = BASE / "inputs.json"
CONTEXT = 1536
BASELINE = "narrow_1917_5120_conditional"
PINNED = "36dd2ec4ccdb1821693508468cab188cdd77f8cc9a1e9e1f466f495f42d59065"


def prompts(panel=None, games=None):
    seen = set()
    for q in questions() if panel is None else panel:
        seen.add((DIRECT, q.prompt))
    for buttons, mapping, target in layouts() if games is None else games:
        for k in (0, 1, 2):
            for moves in itertools.permutations(buttons, k):
                history = "".join(
                    f"Test {x} lit lamp {mapping[buttons.index(x)]}.\n" for x in moves
                )
                seen.add(game_prompt(buttons, history, target))
    return sorted(seen)


def make_tokens():
    """Use the same native tokenization as infer.Student on every legal observation path."""
    from transformers import AutoTokenizer

    student = LAB / compact(SEEDS[0], "joint") / "model"
    tok = AutoTokenizer.from_pretrained(
        student, fix_mistral_regex=True, local_files_only=True
    )
    write(TOKENS, verified_inputs(tok))


def tokenize(tok, requests):
    """Check actual input IDs on every legal path, including both modes."""
    if tok.eos_token_id != 2:
        raise ValueError("Unexpected end token")
    advice = "\n\n" + (path_for("student") / "SYSTEM_PROMPT.txt").read_text()
    result = {}
    for mode, limit in MODES.items():
        long = mode == "deliberating"
        all_ids = []
        for system, question in requests:
            text = tok.apply_chat_template(
                [
                    {"role": "system", "content": system + (advice if long else "")},
                    {"role": "user", "content": question},
                ],
                add_generation_prompt=True,
                tokenize=False,
            )
            ids = tok.encode(
                text + ("[THINK]" if long else "[THINK][/THINK]Response:"),
                add_special_tokens=False,
            )
            if (
                len(ids) + limit >= CONTEXT
                or ids[:2] != [1, 17]
                or (ids[-1] != 34 if long else ids[-4:] != [34, 35, 6566, 1058])
            ):
                raise ValueError("Mismatched native template")
            all_ids.append(ids)
        result[mode] = all_ids
        print(mode, len(all_ids), max(map(len, all_ids)), flush=True)
    return result


def verified_inputs(tok):
    result = tokenize(tok, prompts())
    fp = digest((prompts(), result))
    print("Native input digest", fp, flush=True)
    if fp != PINNED:
        raise ValueError("Native inputs changed")
    return result


def cached():
    ids = read(TOKENS)
    ps = prompts()
    if digest((ps, ids)) != PINNED:
        raise ValueError("Changed tokenization or cases")
    return {m: dict(zip(ps, seqs, strict=True)) for m, seqs in ids.items()}


class Portable:
    def __init__(self, client, slots, mode):
        self.client = client
        self.slots = slots
        self.mode = mode
        self.ids = cached()[mode]
        self.calls = []
        self.branches = None

    def decode(self, r, budget):
        ids = r["tokens"]
        if (
            r["stop_type"] not in ("eos", "limit")
            or r["truncated"]
            or len(ids) != r["tokens_predicted"]
            or not 0 < len(ids) <= budget
            or (r["stop_type"] == "eos") != (ids[-1] == 2)
            or 2 in ids[:-1]
        ):
            raise ValueError("Incomplete response or changed EOS token")
        if ids[-1] != 2:
            return "", len(ids), False
        ids = ids[:-1]
        answer = ids
        if self.mode == "deliberating":
            answer = ids[len(ids) - ids[::-1].index(35) :] if 35 in ids else []
        text = (
            self.client.request("/detokenize", {"tokens": answer})["content"]
            if answer
            else ""
        )
        return text.strip(), len(ids), True

    def complete(self, ids, budget, *, cache_prompt=True):
        if not 0 < len(ids) <= self.slots:
            raise ValueError("Invalid GGUF batch size")
        raw = self.client.request(
            "/completion",
            {
                "prompt": ids,
                "temperature": 0,
                "n_predict": budget,
                "return_tokens": True,
                "cache_prompt": cache_prompt,
                "seed": 1917,
            },
            timeout=360,
        )
        result = raw if isinstance(raw, list) else [raw]
        if [v["index"] for v in result] != list(range(len(ids))):
            raise RuntimeError("Reordered GGUF responses")
        return result

    def generate(self, inputs, budget):
        if budget != MODES[self.mode]:
            raise ValueError("Wrong reasoning budget")
        values = []
        for j in range(0, len(inputs), self.slots):
            ids = [self.ids[p] for p in inputs[j : j + self.slots]]
            start = time.monotonic()
            result = self.complete(ids, budget)
            values.extend(self.decode(r, budget) for r in result)
            if self.branches is not None:
                for prompt, reply in zip(
                    inputs[j : j + self.slots], result, strict=True
                ):
                    self.branches.add(prompt, reply["tokens"])
            self.calls.append(
                [
                    len(result),
                    sum(r["tokens_predicted"] for r in result),
                    time.monotonic() - start,
                ]
            )
        return values


def export_info(name, fmt):
    if fmt.startswith("lookup-"):
        import next_lookup

        if name != next_lookup.b.o.t.SOURCE:
            raise ValueError("Wrong base for lookup transfer")
        return next_lookup.checked(fmt)
    if fmt.startswith("rank-"):
        import channel_deploy as ranked

        if name != ranked.b.o.t.SOURCE:
            raise ValueError("Wrong base model for ranked export")
        return ranked.checked(fmt)
    if fmt.startswith("slim-"):
        import second_width as slim

        if name != slim.b.o.t.SOURCE:
            raise ValueError("Wrong source for second reduction")
        return slim.checked(fmt)

    if fmt.startswith("focus-"):
        import card_focus as f

        if name != f.n.b.o.t.SOURCE:
            raise ValueError("Wrong compact parent")
        return f.info(fmt)
    if fmt.startswith(("cmd-", "gain-")):
        import norm_transfer as gains

        if name != gains.b.o.t.SOURCE:
            raise ValueError("Unexpected scale or command parent")
        return gains.checked(fmt) if fmt in gains.FILES else gains.cmd.checked(fmt)
    if fmt.startswith("cut-"):
        import block_cut as cut

        if name != cut.o.t.SOURCE:
            raise ValueError("Unexpected packed parent")
        return cut.checked(fmt)
    if fmt.startswith("layout-"):
        import source_order as layout

        if name != layout.t.SOURCE:
            raise ValueError("Unexpected ordering parent")
        return layout.checked(fmt)
    if fmt.startswith("routing-"):
        import source_map

        if name != source_map.p.t.SOURCE:
            raise ValueError("Unexpected source-selection parent")
        return source_map.checked(source_map.KEYS[fmt])
    if fmt.startswith("codes-"):
        import code_fit as c

        if name != c.trained.SOURCE:
            raise ValueError("Unexpected projection source")
        return c.checked(c.KEYS[fmt])
    if fmt.startswith("distilled-"):
        import trained_order as trained

        if name != trained.SOURCE:
            raise ValueError("Unexpected sorted source")
        return trained.checked(trained.KEYS[fmt])
    if fmt.startswith("residual-"):
        import ffn_residual as residual

        if name != residual.SOURCE:
            raise ValueError("Unexpected correction source")
        return residual.verified(fmt.removeprefix("residual-"))
    if fmt.startswith("mixed-"):
        import precision_patch

        if name != precision_patch.SOURCE:
            raise ValueError("Unexpected mixed parent")
        return precision_patch.checked(fmt.removeprefix("mixed-"))
    folder = LAB / name / "portable"
    info = read(folder / (fmt + ".json"))
    if any(info[k] != v for k, v in recipe(name, fmt).items()):
        raise RuntimeError("Changed export source")
    if fmt != "BF16" and info["bf16"] != read(folder / "BF16.json")["sha256"]:
        raise RuntimeError("Changed BF16 parent")
    return info


def identity(name, fmt, mode, cpu):
    info = export_info(name, fmt)
    return {
        "inputs": PINNED,
        "weights": info,
        "panel": metadata(info["sha256"], mode),
        "slots": 4 if cpu else BATCH,
        "cpu_threads": 3 if cpu else None,
        "context": 1024 if cpu else CONTEXT,
        "version": 1,
    }


def destination(name, fmt, cpu):
    return BASE / name / ("cpu" if cpu else "gpu") / fmt


def run(name, fmt, mode, cpu=False):
    import resource

    data = identity(name, fmt, mode, cpu)
    fp = data["weights"]["sha256"]
    model = LAB / name / "portable" / (fmt + ".gguf")

    def verify():
        if model.stat().st_size != data["weights"]["bytes"] or checksum(model) != fp:
            raise RuntimeError("Changed GGUF file")

    verify()
    folder = destination(name, fmt, cpu)
    folder.mkdir(parents=True, exist_ok=True)
    spec = folder / (mode + "-plan.json")
    if spec.exists() and read(spec) != data:
        raise RuntimeError("Different portable study")
    write(spec, data)
    log = folder / (mode + ".log")
    start = time.monotonic()
    with (
        log.open("w") as out,
        server(
            model,
            str(BINS / "llama-server"),
            slots=data["slots"],
            log=out,
            show_buffers=True,
            context_per_slot=data["context"],
            cpu_threads=data["cpu_threads"],
        ) as client,
    ):
        check_template(client)
        engine = Portable(client, data["slots"], mode)
        if mode == "deliberating" and fmt == "Q4_K_M" and not cpu:
            from reserved_replay import Branches
            from reserved_replay import variants as replays

            if name in replays():
                from work_curve import Capture, candidates

                engine.branches = Branches(Capture() if name in candidates() else None)
        evaluate(engine, fmt, fp, mode, root=folder.parent)
        if engine.branches is not None:
            engine.branches.replay(
                engine, read(folder / (mode + ".json")), fp, folder / "reserved.json"
            )
    scores = read(folder / (mode + ".json"))
    hits, pairs, _ = validate(scores, fp, mode)
    verify()
    usage = buffers(log.read_text(errors="replace"))
    if not cpu and set(usage) != {"model", "compute", "KV"}:
        raise RuntimeError("GPU buffers missing")
    requests = sum(1 + len(g["moves"]) for g in scores["games"]) + len(scores["rows"])
    complete = sum(c[0] for c in engine.calls) == requests
    write(
        folder / (mode + "-complete.json"),
        {
            "spec": data,
            "buffers": usage,
            "child_peak_kib": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
            "elapsed": time.monotonic() - start,
            "extra_probe_seconds": engine.branches.extra_seconds
            if engine.branches
            else 0,
            "measurements": engine.calls if complete else [],
            "digest": digest(scores),
        },
    )
    print(
        name,
        fmt,
        mode,
        sum(hits.values()),
        sum(pairs.values()),
        sum(g["correct"] for g in scores["games"]),
        flush=True,
    )


def variants():
    from depth_fit import model

    yield model(SEEDS[0], "weak"), "Early route edit"
    yield model(SEEDS[0], "weakpermuted"), "Relabeled route edit"
    for arm in ("joint", "mentor", "path", "thin"):
        yield (
            compact(SEEDS[0], arm),
            {
                "joint": "Transplant",
                "mentor": "Teacher labels",
                "path": "Mapped blocks",
                "thin": "Thin transplant",
            }[arm],
        )


def checked(name, fmt, mode, cpu=False):
    folder = destination(name, fmt, cpu)
    info = read(folder / (mode + "-complete.json"))
    spec = identity(name, fmt, mode, cpu)
    if info["spec"] != spec:
        raise ValueError("Wrong portable configuration")
    data = read(folder / (mode + ".json"))
    if digest(data) != info["digest"]:
        raise ValueError("Changed portable result")
    validate(data, spec["weights"]["sha256"], mode)
    return data, info


def formats(name, mode):
    from depth_fit import label

    if mode == "direct" and name in (label(SEEDS[0], "base"), label(SEEDS[0], "weak")):
        return ("BF16", "Q4_K_M", *SMALL_FORMATS)
    return ("BF16", "Q4_K_M")


def jobs():
    from campaign import Work
    from dispatch_portable import BASE as DEPLOY
    from route_suffix import FMT as SUFFIX_FORMAT
    from route_suffix import done as suffix_done

    yield Work(
        "reason-inputs",
        TOKENS,
        ("./torch-run", "portable_reasoning.py", "inputs"),
        (LAB / compact(SEEDS[0], "joint") / "compact.json",),
    )
    for mode in MODES:
        for name, _ in variants():
            for fmt in formats(name, mode):
                marker = destination(name, fmt, False) / (mode + "-complete.json")
                source_check = (
                    suffix_done(name.rsplit("_", 1)[1], SUFFIX_FORMAT)
                    if name.startswith("stepfit_")
                    else DEPLOY / name / fmt / "complete.json"
                )
                if fmt in SMALL_FORMATS:
                    source_check = suffix_done(
                        "weak" if name.startswith("stepfit_") else "base", fmt
                    )
                yield Work(
                    f"reason-gguf-{name}-{fmt}-{mode}",
                    marker,
                    (
                        "flock",
                        ".local/gpu.lock",
                        "python3",
                        "-u",
                        "memory_watch.py",
                        "portable_reasoning.py",
                        name,
                        fmt,
                        mode,
                    ),
                    (
                        TOKENS,
                        source_check,
                        ROOT / "teacher/complete.json",
                    ),
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=["inputs", BASELINE, *(n for n, _ in variants())])
    p.add_argument("fmt", choices=["BF16", "Q4_K_M", *SMALL_FORMATS], nargs="?")
    p.add_argument("mode", choices=MODES, nargs="?")
    p.add_argument("--cpu", action="store_true")
    args = p.parse_args()
    if args.name == "inputs":
        make_tokens()
    elif not args.fmt or not args.mode:
        p.error("Supply format and mode")
    elif args.fmt not in formats(args.name, args.mode):
        p.error("Format not registered for this comparison")
    elif args.cpu != (args.name == BASELINE) or (
        args.cpu and (args.fmt, args.mode) != ("Q4_K_M", "direct")
    ):
        p.error("The supplemental CPU control uses only Q4_K_M direct")
    else:
        run(args.name, args.fmt, args.mode, args.cpu)
