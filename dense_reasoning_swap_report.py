"""Report fixed-input and in-runtime errors separately from paired choice movements."""

import dense_reasoning_swap_analysis as analysis
from dense_channel_report import table
from followups import row

ANCHOR = "does-the-compressed-model-send-a-different-signal-to-the-last-edit"


def report():
    if not analysis.DONE.exists():
        return []
    doc = analysis.checked()
    errors, choices = [], []
    for name in analysis.PANELS:
        item = doc[name]
        errors.append(row(name, *(f"{k:.5f}" for k in item["errors"])))
        for key in analysis.MODES:
            data = item["choices"][key]
            choices.append(row(name, key, *(f"{v:.5f}" for v in data[:3]), *data[3:]))
    return [
        f"**Does the compressed model send a different signal to the last edit?** [Protocol](ACTIVATIONS.md#{ANCHOR}).",
        "",
        f'<a id="{ANCHOR}"></a>',
        "",
        "Compare two independent diagnostic groups of 48 requests. Input measures the relative change in the final gated vector from the BF16 reference. Upstream applies the unrounded edit to both sets of inputs. Total compares the actual residual change with the intended change on BF16 inputs. Local uses the intended change on the compressed model's own inputs as reference. Restored uses the matching BF16 vector in both deployed models. Relative errors are norm ratios and do not add.",
        "",
        *table("Set/Input/Upstream/Total/Local/Restored", errors, 1),
        "Native uses the file's own input. Same replaces that input with the corresponding BF16 vector. Opposite uses the other side of the pair. Before and after refer to the unedited and edited GGUF. Margins compare the teacher's token with the alternative from the paired problem. Positive counts increased paired margins out of 24. First counts teacher tokens ranked above the whole vocabulary out of 48. Pairs require both first choices and flips count changes of top token.",
        "",
        *table(
            "Set/Input/Margin before/Margin after/Change/Positive/First before/First after/Pairs before/Pairs after/Flips",
            choices,
            2,
        ),
    ]
