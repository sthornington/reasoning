"""Repeat the three single-position CPU checks on independently loaded GGUF files."""

import math
import os
import struct
import subprocess

import rule_depth_fit as fit
import rule_depth_trace as t


def runner(start):
    if start not in t.STARTS:
        raise ValueError("Invalid cut")
    src = t.CPP.read_text()
    a = src.index("    static const char * names")
    b = src.index("    bool ready=")
    src = (
        src[:a]
        + '    static const char * names[]={"l_out-'
        + str(start)
        + '"};\n'
        + src[b:]
    )
    for old, new in [
        ("r.stage<9", "r.stage<1"),
        ("enable ? 9 : 0", "enable ? 1 : 0"),
        ("r.stage<6 && r.stage%2==0 ? 4864 : 3072", "3072"),
        (
            "2386197504ULL",
            str(fit.PARAMETERS) + "ULL && llama_model_n_layer(model)==16",
        ),
        ("if(i%12==0)", "if(false)"),
        (
            'require(logits,"Missing prediction");',
            'require(logits,"Missing prediction"); for(int j=0;j<size;++j) require(std::isfinite(logits[j]),"Bad logit");',
        ),
    ]:
        if src.count(old) != 1:
            raise ValueError("Changed capture driver")
        src = src.replace(old, new)
    return src


def examples(start):
    index = t.STARTS.index(start)
    width = t.WIDTH + t.HIDDEN
    first = index * width + t.WIDTH
    last = len(t.STARTS) * width + index * t.HIDDEN
    selected = {}
    offset = 0
    with t.STATES.open("rb") as fp:
        for kind, split, seq, pos, _ in t.calibration():
            n = len(pos)
            if split == "check" and kind not in selected:
                if pos[-1] != len(seq) - 1:
                    raise ValueError("Wrong position")
                values = []
                for skip in (first, last):
                    fp.seek(4 * (offset + skip * n + t.HIDDEN * (n - 1)))
                    values.append(struct.unpack("<3072f", fp.read(t.HIDDEN * 4)))
                selected[kind] = (seq, *values)
            offset += n * t.STRIDE
    if set(selected) != set(fit.KINDS):
        raise ValueError("Missing control")
    return selected


def measure(arm, selected, path):
    result = {}
    with path.open("rb") as fp:
        for k, (_, before, target) in selected.items():
            got = struct.unpack("<3072f", fp.read(3072 * 4))
            ratio = math.dist(got, target) / math.dist(before, target)
            if not math.isfinite(ratio) or (arm == "cut" and before != got):
                raise ValueError("Unexpected native state")
            result[k] = round(ratio, 4)
        if fp.read(1):
            raise ValueError("Unexpected data")
    return result


def run():
    data = fit.checked()
    start = data["start"]
    src = t.ROOT / "verify-native.cpp"
    exe = t.ROOT / "verify-native"
    src.write_text(runner(start))
    t.r.test.t.build(src, exe)
    selected = examples(start)
    payload = "3\n" + "".join(
        " ".join(map(str, (len(seq), *seq, 1, len(seq) - 1))) + "\n"
        for seq, _, _ in selected.values()
    )
    for arm in fit.ARMS:
        out = t.ROOT / ("verify-" + arm + ".bin")
        with out.with_suffix(".log").open("wb") as log:
            p = subprocess.run(
                [str(exe), str(fit.path(arm)), str(out)],
                input=payload.encode(),
                env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
                stdout=subprocess.PIPE,
                stderr=log,
                check=True,
            )
        if (
            p.stdout != b"verified 3\n"
            or fit.checksum(fit.path(arm)) != data["files"][arm]["sha256"]
        ):
            raise ValueError("Changed deployment")
        print(arm, measure(arm, selected, out))


if __name__ == "__main__":
    run()
