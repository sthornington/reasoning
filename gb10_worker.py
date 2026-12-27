"""Worker extension for the pinned vLLM teacher image on unified memory."""

from vllm.utils import mem_utils


class ReleaseCacheEarly:
    """Import in each worker before loading weights. No extra RPC methods."""


# vLLM 0.27.1 already checks after each module during Marlin repacking.
# At its default 80% usage, a single temporary allocation can cross our
# 24 GiB stop threshold on a 121.6 GiB host before the cache is freed.
# Start returning unused blocks at 72% usage. Keep the host guard independent.
if hasattr(mem_utils, "_UMA_PRESSURE_THRESHOLD"):
    mem_utils._UMA_PRESSURE_THRESHOLD = min(mem_utils._UMA_PRESSURE_THRESHOLD, 0.72)
    print(
        "vLLM UMA cache release threshold",
        mem_utils._UMA_PRESSURE_THRESHOLD,
        flush=True,
    )
else:
    raise RuntimeError("Review cache control for this version of vLLM")
