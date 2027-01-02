"""Test equal-byte channel allocations after a real text-only file round trip."""

import gc
import shutil
import sys
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

import dense_reasoning_codec as codec
import dense_reasoning_rank as r
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
ROOT = r.ROOT / "packed"
b, q = r.b, r.q
SENSITIVE, UNIFORM, ENERGY, RANDOM, QUIET = ARMS = (
    "sensitive",
    "uniform",
    "energy",
    "random",
    "quiet",
)
TEXT = 3429006336
BYTES = 2025277449


def marker(arm, mode):
    if arm not in ARMS or mode not in b.ref.MODES:
        raise ValueError("Unknown file or mode")
    return ROOT / arm / (mode + ".json")


@cache
def config(arm, mode):
    marker(arm, mode)
    r.checked()
    return {
        "driver": checksum(SCRIPT),
        "codec": checksum(Path(codec.__file__)),
        "rank": read(r.DONE)["digest"],
        "arm": arm,
        "source": [b.config(b.SMALL, s, mode) for s in b.FORMS],
        "control": read(b.receipt(b.SMALL, mode))["digest"],
        "bits": list(codec.FLAT if arm == UNIFORM else codec.MIXED),
    }


@cache
def stage(arm, form):
    trial = isolated(b.ref)
    trial.ROOT = ROOT / arm / form
    trial.panel = b.stage(b.SMALL, form).panel
    trial.config = lambda mode: {**config(arm, mode), "form": form}
    return trial


def validated(arm, mode, file=None):
    data = b.ref.STORE.load(file or marker(arm, mode), config(arm, mode))
    if (
        set(data)
        != {"weights", "package", "model", "parameters", "peak", "load", "forms"}
        or data["weights"] != BYTES
        or not BYTES < data["package"] < 2**31
        or data["parameters"] != TEXT
        or data["peak"] < TEXT * 2
        or not 0 < data["load"] < 3600
        or len(data["model"]) != 64
        or data["forms"]
        != [read(stage(arm, s).marker(mode))["digest"] for s in b.FORMS]
    ):
        raise ValueError("Unverified packed student")
    if mode == b.LONG and data["model"] != validated(arm, b.DIRECT)["model"]:
        raise ValueError("Different precision between budgets")
    for s in b.FORMS:
        result = stage(arm, s).checked(mode)
        if any(
            n != b.ref.limit(mode) for _, n, done in result[1] + result[2] if not done
        ):
            raise ValueError("Unaccounted stop")
    return data


def token_fingerprint(tok):
    frames = []
    for s in b.FORMS:
        for system, user in b.test.cohort().requests(s):
            text = tok.apply_chat_template(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                add_generation_prompt=True,
                tokenize=False,
            )
            for suffix in ("[THINK]", "[THINK][/THINK]Response:"):
                frames.append(tok.encode(text + suffix, add_special_tokens=False))
    return b.digest([frames, tok.pad_token_id, tok.eos_token_id, tok.padding_side])


def build(folder, arm):
    import numpy as np
    import torch

    from rule_cross import signature

    if signature(b.SMALL) != b.SOURCES[b.SMALL]:
        raise ValueError("Unexpected base model")
    engine = b.infer.Student(direct=True)
    data = torch.from_numpy(
        np.fromfile(r.SCORES, dtype="<f4").reshape(2, r.DEPTH, r.WIDTH)
    )
    if arm == UNIFORM:
        order = torch.arange(r.WIDTH).expand(r.DEPTH, -1)
    else:
        order = r.ranks(data)[arm]
    n = codec.write(
        folder, engine, order, codec.FLAT if arm == UNIFORM else codec.MIXED
    )
    if n != TEXT or (folder / "text.bin").stat().st_size != BYTES:
        raise ValueError("Different text model size")
    return token_fingerprint(engine.tok)


def reload(folder, tokens):
    import torch

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    start = monotonic()
    tok, model = codec.load(folder)
    torch.cuda.synchronize()
    info = {
        "weights": (folder / "text.bin").stat().st_size,
        "model": (folder / "text.sha256").read_text(),
        "parameters": model.num_parameters(),
        "package": sum(f.stat().st_size for f in folder.rglob("*") if f.is_file()),
        "load": monotonic() - start,
    }
    if token_fingerprint(tok) != tokens:
        raise ValueError("Tokenizer changed on reload")
    student = b.infer.Student.__new__(b.infer.Student)
    student.tok, student.model, student.guidance, student.thinking = (
        tok,
        model,
        "",
        False,
    )
    return b.Engine(student), info


def run(arm, mode):
    import torch

    torch.set_num_threads(3)
    if marker(arm, mode).exists():
        return validated(arm, mode)
    b.verified(b.SMALL, mode)
    cfg = config(arm, mode)
    if shutil.disk_usage("/dev/shm").free < BYTES + 32 * 2**20:
        raise RuntimeError("Need 2 GiB of private shared memory")
    with TemporaryDirectory(dir="/dev/shm") as folder:
        path = Path(folder)
        tokens = build(path, arm)
        print("Wrote sorted text checkpoint", arm, BYTES, flush=True)
        engine, info = reload(path, tokens)
    print("Generating from the reloaded model", arm, mode, flush=True)
    for s in b.FORMS:
        trial = stage(arm, s)
        trial.ROOT.mkdir(exist_ok=True, parents=True)
        trial.run(mode, engine)
        print(
            "Checked packed student",
            arm,
            mode,
            s,
            sum(v[1] for v in trial.checked(mode)[0].values()),
            flush=True,
        )
    info.update(
        peak=torch.cuda.max_memory_allocated(),
        forms=[read(stage(arm, s).marker(mode))["digest"] for s in b.FORMS],
    )
    b.ref.STORE.save(marker(arm, mode), cfg, info, lambda f: validated(arm, mode, f))
    return validated(arm, mode)


def jobs(mode):
    from campaign import Work

    for arm in ARMS:
        deps = [r.DONE, b.receipt(b.SMALL, mode)]
        if mode == b.LONG:
            deps.append(marker(arm, b.DIRECT))
        yield Work(
            f"reasoning-precision-{mode}-{arm}",
            marker(arm, mode),
            ("./torch-run", SCRIPT.name, arm, mode),
            tuple(deps),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        print("Verified packed model", run(*sys.argv[1:]))
