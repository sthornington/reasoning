"""Allow slow BF16 CPU batches to finish without changing the scoring protocol."""

import sys

import dense_reasoning_cpu as cpu
from route_revision import report_identifiers

WAIT = 1200


class SlowBatch(cpu.mac_core.Endpoint):
    def request(self, path, body=None, timeout=120):
        if path == "/completion":
            timeout = max(WAIT, timeout)
        return super().request(path, body, timeout=timeout)


def main(kind):
    endpoint = cpu.mac_core.Endpoint
    try:
        if kind == "BF16":
            print("BF16 CPU completion timeout in seconds", WAIT, flush=True)
            cpu.mac_core.Endpoint = SlowBatch
        with report_identifiers():
            cpu.evaluate(kind)
    finally:
        cpu.mac_core.Endpoint = endpoint


if __name__ == "__main__":
    main(sys.argv[1])
