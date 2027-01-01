"""Report an output reconstruction screen separately from behavioural testing."""

import dense_three_group_repair as repair
from dense_channel_report import table
from followups import row

screen = repair.screen
TITLE = "**Can we remove whole groups from block 13?**"
ANCHOR = "can-we-remove-whole-groups-from-block-13"


def milestones():
    yield screen.READY
    yield repair.READY


def pct(values):
    return [f"{v:.2%}" for v in values]


def report():
    if not screen.READY.exists():
        return []
    ref = screen.checked()
    rows = []
    for k in screen.COUNTS:
        for arm in screen.ARMS:
            _, fit, test = ref["plans"][str(k)][arm]
            rows.append(row(k, arm, ref["layer"] * k // screen.N, *pct(fit + test)))
    body = [
        TITLE + " [Protocol](ACTIVATIONS.md#" + ANCHOR + ").",
        "",
        '<a id="' + ANCHOR + '"></a>',
        "",
        f"The 15-block model stores {ref['ffn']:,} bytes of feed-forward matrices, with {ref['layer']:,} in block 13. Each of its 20 groups contains 256 channels. We protected four groups. Before substituting the recorded products, the four measured channels had {ref['drift']:.2%} relative reconstruction error.",
        "",
        "Each entry measures missing output norm relative to the intact output. Lower is better. Fit covers 864 reasoning prompts and 752 command prefixes. Check covers 288 prompts and 376 prefixes, separated by scenario and command name. Change measures sensitivity to one altered premise. The earlier command states are a proxy. Bytes count potentially removable base weights in this layer.",
        "",
        *table(
            "Groups cut/Choice/Bytes/Fit prompt/Fit change/Fit command/Check prompt/Check change/Check command",
            rows,
            2,
        ),
    ]
    if not repair.READY.exists():
        return body
    data = repair.checked()
    rows = []
    for k in screen.COUNTS:
        gross = ref["layer"] * k // screen.N
        rows.append(row(k, "none", 0, 0, gross, *pct(ref["plans"][str(k)]["joint"][2])))
        for arm in repair.ARMS:
            for r in repair.RANKS:
                err, _ = data[str(k)][arm][str(r)]
                size = repair.path(k, arm, r).stat().st_size
                rows.append(row(k, arm, r, size, gross - size, *pct(err)))
    return [
        *body,
        "Using the joint selection, we predicted the missing output from the retained output. Plain fits prompts and commands. Paired also fits the response to changed evidence. Shuffle breaks input–target pairing within each of those three sources. Added counts saved half-precision factor bytes. Net subtracts that cost from potential matrix savings. All three errors use the check split. No narrower executable or generated answer is measured here.",
        "",
        *table(
            "Groups cut/Fit/Rank/Added/Net/Prompt/Change/Command",
            rows,
            2,
        ),
    ]
