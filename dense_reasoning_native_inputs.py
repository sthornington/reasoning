"""Verify a pre-existing unedited GGUF parent and pin exact per-request input IDs."""

from contextlib import ExitStack
from functools import cache
from pathlib import Path

import dense_reasoning_output_eval as test
import mac_core
from binding_portable import checksum, native_identity
from skills_probe import LAB
from width_study import read

b = test.b
SCRIPT = Path(__file__)
ROOT = b.ROOT / "gguf"
DONE = ROOT / "inputs.json"
BASE = LAB / "fullwidth_plain"
DIRECT = b.DIRECT
FORMATS = ("Q4_K_M", "BF16")
TEXT = 3429006336


def model(kind):
    if kind not in FORMATS:
        raise ValueError("Unknown native file")
    return BASE / "portable" / (kind + ".gguf")


def meta(kind):
    return read(model(kind).with_suffix(".json"))


@cache
def config():
    test.repeat.checked()
    export = read(BASE / "export.json")
    transfer = read(BASE / "transfer.json")
    if (
        export["parameters"] != TEXT
        or transfer["arm"] != "plain"
        or transfer["norms"]
        or transfer["model"] != export["digest"]
    ):
        raise ValueError("Expected the unedited text parent")
    for kind in FORMATS:
        info = meta(kind)
        if (
            info["format"] != kind
            or info["parameters"] != TEXT
            or info["source"] != export["digest"]
            or info["bytes"] != model(kind).stat().st_size
        ):
            raise ValueError("Wrong source for GGUF")
    if meta("Q4_K_M")["bf16"] != meta("BF16")["sha256"]:
        raise ValueError("Mismatched quantization source")
    return {
        "scripts": [
            checksum(p) for p in (SCRIPT, test.SCRIPT, Path(mac_core.__file__))
        ],
        "source": b.SOURCES[b.SMALL],
        "text": export,
        "inputs": [test.cohort(k).validate() for k in test.PANELS],
        "files": [meta(k) for k in FORMATS],
        "repeat": read(test.repeat.DONE)["digest"],
    }


def requests():
    return [
        prompt
        for p in test.PANELS
        for form in b.FORMS
        for prompt in test.cohort(p).requests(form)
    ]


@cache
def checked(file=None):
    rows = b.ref.STORE.load(file or DONE, config())
    prompts = requests()
    if len(set(prompts)) != 2304 or len(rows) != len(prompts):
        raise ValueError("Missing inputs")
    for ids in rows:
        if (
            ids[:2] != [1, 17]
            or ids[-4:] != [34, 35, 6566, 1058]
            or len(ids) + b.ref.limit(DIRECT) > 512
            or any(type(t) is not int or t < 0 or t >= 131072 for t in ids)
        ):
            raise ValueError("Unexpected student tokenization")
    return dict(zip(prompts, rows, strict=True))


def run():
    import hashlib

    import torch
    from transformers import AutoTokenizer

    from route_parent import original
    from rule_cross import signature

    cfg = config()
    if DONE.exists():
        checked()
        return
    if signature(b.SMALL) != cfg["source"]:
        raise ValueError("Original checkpoint changed")
    torch.set_num_threads(2)
    with ExitStack() as stack:
        weights = original(read(BASE / "transfer.json")["spec"], stack)
        digest = hashlib.sha256()
        for key in sorted(weights):
            digest.update(key.encode())
            digest.update(weights[key].view(torch.uint8).numpy())
        if digest.hexdigest() != cfg["text"]["digest"]:
            raise ValueError("Original and exported text weights differ")
    if native_identity(BASE / "model/model.safetensors") != cfg["text"]["digest"]:
        raise ValueError("Source of conversion changed")
    for fmt in FORMATS:
        if checksum(model(fmt)) != meta(fmt)["sha256"]:
            raise ValueError("Changed physical file")
    print("Verified original, text export and GGUFs", flush=True)
    tok = AutoTokenizer.from_pretrained(
        b.infer.path_for(b.SMALL), padding_side="left", fix_mistral_regex=True
    )
    rows = []
    for system, user in requests():
        native = (
            tok.apply_chat_template(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                add_generation_prompt=True,
                tokenize=False,
            )
            + "[THINK][/THINK]Response:"
        )
        if native != mac_core.render(system, user):
            raise ValueError("Different chat formatting")
        rows.append(tok.encode(native, add_special_tokens=False))
    ROOT.mkdir(parents=True, exist_ok=True)
    b.ref.STORE.save(DONE, cfg, rows, checked)
    print("Verified template and native requests", len(checked()), flush=True)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
