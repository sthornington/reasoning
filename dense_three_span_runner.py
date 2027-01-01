"""Read the same comparison and command tensors after renumbering the last block."""

import re
from functools import cache
from pathlib import Path

import dense_three_span_cut as cut
import dense_three_threshold_runner as original
from dense_action_parent import isolated

SCRIPT = Path(__file__)
ROOT = cut.ROOT
EXE, BUILD = ROOT / "short", ROOT / "short.json"


def program():
    code = original.program()
    for old, new in (
        ("llama_model_n_layer(model) == 19", "llama_model_n_layer(model) == 15"),
        ('"l_out-18"', '"l_out-14"'),
        ('"ffn_swiglu-18"', '"ffn_swiglu-14"'),
    ):
        if code.count(old) != 1:
            raise ValueError("Unrecognized readout")
        code = code.replace(old, new)
    return code


@cache
def instrument():
    z = isolated(original.logic.native)
    z.ROOT, z.EXE, z.BUILD, z.SCRIPT, z.program = ROOT, EXE, BUILD, SCRIPT, program
    built = z.built
    z.built = lambda file=BUILD: built(file)
    return z


def memory(text):
    for name, count in (("n_head", 16), ("n_head_kv", 4), ("n_layer", 15)):
        if re.findall(r"\b" + name + r"\s*=\s*(\d+)", text) != [str(count)]:
            raise ValueError("Incorrect short architecture")
    kv = re.findall(r"CUDA0 KV buffer size =\s*([0-9.]+) MiB", text)
    if len(kv) != 1 or float(kv[0]) != 15:
        raise ValueError("Incorrect short cache")
    return (float(kv[0]), *cut.gain.prior.compact.prior.bridge.memory(text))


def job():
    from campaign import Work

    return Work(
        "delivery-build",
        BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name),
        (original.BUILD,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        instrument().build()
        instrument().built()
        print("Verified 15-block runner")
