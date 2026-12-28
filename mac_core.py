"""Run the small research model with a local llama-server. Standard library only."""

import argparse
import contextlib
import json
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from local_archive import ask


def render(system, question):
    return f"<s>[SYSTEM_PROMPT]{system}[/SYSTEM_PROMPT][INST]{question}[/INST][THINK][/THINK]Response:"


def verify_adapter(client, adapter):
    active = client.request("/lora-adapters")
    if (
        len(active) != 1
        or active[0]["scale"] != 1
        or not Path(active[0]["path"]).samefile(adapter)
    ):
        raise ValueError("Inactive LoRA")


class Endpoint:
    def __init__(self, port):
        self.url = f"http://127.0.0.1:{port}"
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def request(self, path, body=None, timeout=120):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(
            self.url + path, data, headers={"Content-Type": "application/json"}
        )
        with self.opener.open(req, timeout=timeout) as response:
            return json.load(response)

    def tokens(self, system, question):
        return self.request(
            "/tokenize",
            {
                "content": render(system, question),
                "add_special": False,
                "parse_special": True,
            },
        )["tokens"]

    def generate(self, prompts, budget):
        ids = [self.tokens(*prompt) for prompt in prompts]
        if not all(
            row[0] == 1 and row[1] == 17 and row[-4:-2] == [34, 35] for row in ids
        ):
            raise ValueError("Unexpected Ministral control tokens")
        reply = self.request(
            "/completion",
            {
                "prompt": ids,
                "temperature": 0,
                "n_predict": budget,
                "cache_prompt": True,
                "seed": 1917,
            },
        )
        results = reply if isinstance(reply, list) else [reply]
        if len(prompts) != len(results):
            raise RuntimeError("Incomplete result set")
        return [
            (r["content"].strip(), r["tokens_predicted"], r["stop_type"] == "eos")
            for r in results
        ]


@contextlib.contextmanager
def server(
    model,
    executable="llama-server",
    slots=1,
    log=None,
    context_per_slot=512,
    *,
    show_buffers=False,
    cpu_threads=None,
    adapter=None,
):
    if not Path(model).is_file():
        raise FileNotFoundError(model)
    if not shutil.which(executable):
        raise RuntimeError(
            "Install llama.cpp or supply --server with the llama-server path"
        )
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    client = Endpoint(port)
    cmd = [
        executable,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "-m",
        str(model),
        "-ngl",
        "99" if cpu_threads is None else "0",
        "-np",
        str(slots),
        "-c",
        str(max(slots * context_per_slot, 4096)),
        "--no-webui",
        "--no-warmup",
    ]
    if adapter is not None:
        if not Path(adapter).is_file():
            raise FileNotFoundError(adapter)
        cmd.extend(["--lora", str(adapter)])
    if show_buffers:
        cmd.extend(["-lv", "4"])
    if cpu_threads is not None:
        if not isinstance(cpu_threads, int) or cpu_threads < 1:
            raise ValueError("Expected positive CPU thread count")
        cmd.extend(
            [
                "--device",
                "none",
                "-t",
                str(cpu_threads),
                "-tb",
                str(cpu_threads),
                "-b",
                "256",
                "-ub",
                "128",
            ]
        )
    with subprocess.Popen(
        cmd, stdout=log or sys.stderr, stderr=subprocess.STDOUT
    ) as process:
        try:
            deadline = time.monotonic() + 150
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(
                        f"llama-server exited with code {process.returncode}"
                    )
                try:
                    if client.request("/health", timeout=1).get("status") == "ok":
                        break
                except (urllib.error.URLError, TimeoutError):
                    time.sleep(0.25)
            else:
                raise TimeoutError("llama-server failed to start")
            client.pid = process.pid
            yield client
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=12)
                except subprocess.TimeoutExpired:
                    process.kill()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", type=Path)
    p.add_argument(
        "question",
        nargs="?",
        default="A pack holds 6 labels. I have 7 packs and discard 5 labels. How many remain? Give only the integer.",
    )
    p.add_argument("--server", default="llama-server")
    p.add_argument(
        "--archive", type=Path, help="Local text file with one record per line"
    )
    args = p.parse_args()
    with server(args.model, args.server) as engine:
        records = None
        if args.archive:
            records = [
                s.strip() for s in args.archive.read_text().splitlines() if s.strip()
            ]
        text, key, evidence = ask(engine, args.question, records)
        if records is not None:
            print("Second query", key or "[none]")
            for i, row in enumerate(evidence, 1):
                print("Record", i, row)
        print(text)
