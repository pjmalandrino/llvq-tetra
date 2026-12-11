#!/usr/bin/env python3
"""A live terminal view of one llvq answer: tokens a second and memory, as the answer streams.

    uv run ops/llvq_live.py                                   # inkling2:mini on 127.0.0.1:11435
    uv run ops/llvq_live.py --model qwen3:4b --prompt "..."   # any served model, any prompt

It sends one request to the running `llvq serve` (Ollama route `/api/chat`, streamed) and redraws the screen a few
times a second. Nothing here is a measurement for the journals: the tokens a second it draws are counted on the
client, chunk by chunk, so they include the network and the JSON. The last line, labelled "server", is the
server's own count and duration from the final chunk, which is the figure to quote.

Memory:
  - an NVIDIA card: `nvidia-smi`, used and total on device 0, the card's utilisation and power;
  - otherwise (a Mac, the CPU): the resident set of the `llvq` server process from `ps`, beside the machine's
    total. On a Mac the GPU shares that memory, so the resident set is the closest plain figure, not a GPU figure.
The size the server reports for the loaded model (`/api/ps`) is drawn beside either.

Standard library only. Ctrl-C stops the view and leaves the server running.
"""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import sys
import textwrap
import threading
import time
import urllib.request

DEFAULT_PROMPT = (
    "Write a Rust function that parses a CSV line with quoted fields, then explain how it handles "
    "escaped quotes and why each branch is needed."
)

BAR = "█"
SPARK = " ▁▂▃▄▅▆▇█"


def run(cmd: list[str]) -> str | None:
    """Output of a short command, or None when it is missing or fails."""
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=2, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


class Memory:
    """Polls memory in a thread, so a slow `nvidia-smi` never stalls the drawing."""

    def __init__(self, host: str, model: str) -> None:
        self.host, self.model = host, model
        self.lines: list[str] = ["memory: reading..."]
        self.has_nvidia = shutil.which("nvidia-smi") is not None
        self.total_ram = self._total_ram()
        self.stop = threading.Event()
        threading.Thread(target=self._loop, daemon=True).start()

    @staticmethod
    def _total_ram() -> int | None:
        if platform.system() == "Darwin":
            out = run(["sysctl", "-n", "hw.memsize"])
            return int(out) if out and out.isdigit() else None
        try:
            with open("/proc/meminfo") as f:
                for line in f:
                    if line.startswith("MemTotal:"):
                        return int(line.split()[1]) * 1024
        except OSError:
            pass
        return None

    def _served_size(self) -> int | None:
        try:
            with urllib.request.urlopen(f"http://{self.host}/api/ps", timeout=1) as r:
                for m in json.load(r).get("models", []):
                    if m.get("name", "").split(":")[0] == self.model.split(":")[0]:
                        return int(m.get("size_vram") or m.get("size") or 0) or None
        except (OSError, ValueError):
            pass
        return None

    @staticmethod
    def _server_rss() -> int | None:
        pids = (run(["pgrep", "-x", "llvq"]) or "").split()
        total = 0
        for pid in pids:
            out = run(["ps", "-o", "rss=", "-p", pid])
            if out and out.strip().isdigit():
                total += int(out.strip()) * 1024
        return total or None

    def _read(self) -> list[str]:
        lines = []
        if self.has_nvidia:
            out = run(["nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu,power.draw",
                       "--format=csv,noheader,nounits", "-i", "0"])
            if out:
                name, used, total, util, power = [x.strip() for x in out.split(",")]
                used_b, total_b = float(used) * 2**20, float(total) * 2**20
                lines.append(f"GPU  {name}   util {util} %   power {power} W")
                lines.append(f"VRAM {gauge(used_b, total_b)}  {gib(used_b)} / {gib(total_b)}")
        rss = self._server_rss()
        if rss is not None:
            label = "RAM " if not self.has_nvidia else "host"
            tail = f" / {gib(self.total_ram)}" if self.total_ram else ""
            bar = gauge(rss, self.total_ram) + "  " if self.total_ram else ""
            lines.append(f"{label} {bar}{gib(rss)}{tail}   (resident set of the llvq server)")
        size = self._served_size()
        if size:
            lines.append(f"model as the server reports it: {gib(size)}")
        return lines or ["memory: no nvidia-smi, and no llvq process found"]

    def _loop(self) -> None:
        while not self.stop.is_set():
            self.lines = self._read()
            self.stop.wait(0.5)


def gib(b: float | None) -> str:
    return "?" if b is None else f"{b / 2**30:.2f} GiB"


def gauge(x: float, total: float | None, width: int = 30) -> str:
    if not total:
        return ""
    n = max(0, min(width, round(width * x / total)))
    return "[" + BAR * n + " " * (width - n) + "]"


def sparkline(values: list[float], width: int) -> str:
    vals = values[-width:]
    if not vals:
        return ""
    top = max(vals) or 1.0
    return "".join(SPARK[min(len(SPARK) - 1, int(v / top * (len(SPARK) - 1) + 0.5))] for v in vals)


class Stream:
    """The answer as it arrives, and the client-side timings."""

    def __init__(self) -> None:
        self.text = ""
        self.t_sent = time.perf_counter()
        self.t_first: float | None = None
        self.stamps: list[float] = []  # one per content chunk
        self.final: dict | None = None
        self.error: str | None = None
        self.done = False

    def rate_now(self, window: float = 1.0) -> float:
        if len(self.stamps) < 2:
            return 0.0
        end = self.stamps[-1] if self.done else time.perf_counter()
        recent = [t for t in self.stamps if t >= end - window]
        span = end - recent[0] if len(recent) > 1 else 0.0
        return (len(recent) - 1) / span if span > 0 else 0.0

    def rate_mean(self) -> float:
        if len(self.stamps) < 2:
            return 0.0
        return (len(self.stamps) - 1) / (self.stamps[-1] - self.stamps[0])


def consume(host: str, model: str, prompt: str, s: Stream) -> None:
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}],
                       "stream": True}).encode()
    req = urllib.request.Request(f"http://{host}/api/chat", data=body,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            for raw in r:
                if not raw.strip():
                    continue
                chunk = json.loads(raw)
                if "error" in chunk:
                    s.error = str(chunk["error"])
                    break
                piece = (chunk.get("message") or {}).get("content", "")
                if piece:
                    now = time.perf_counter()
                    if s.t_first is None:
                        s.t_first = now
                    s.stamps.append(now)
                    s.text += piece
                if chunk.get("done"):
                    s.final = chunk
                    break
    except (OSError, ValueError) as e:
        s.error = f"{type(e).__name__}: {e}"
    s.done = True


def draw(model: str, host: str, s: Stream, mem: Memory, history: list[float]) -> None:
    cols, rows = shutil.get_terminal_size((100, 30))
    out = [f"\x1b[1mllvq live\x1b[0m   {model}   http://{host}   {platform.system()}"]
    out.append("─" * cols)
    ttft = f"{(s.t_first - s.t_sent):.2f} s" if s.t_first else "..."
    out.append(f"tok/s now  \x1b[1;32m{s.rate_now():7.1f}\x1b[0m   mean {s.rate_mean():7.1f}   "
               f"tokens {len(s.stamps):5d}   first token {ttft}")
    out.append("tok/s      " + sparkline(history, cols - 12))
    out.append("─" * cols)
    out.extend(mem.lines)
    out.append("─" * cols)
    if s.final:
        f = s.final
        ev, evd = f.get("eval_count"), f.get("eval_duration")
        pc, pd = f.get("prompt_eval_count"), f.get("prompt_eval_duration")
        dec = f"decode {ev / (evd / 1e9):.1f} tok/s ({ev} tokens)" if ev and evd else "decode ?"
        pre = f"prefill {pc / (pd / 1e9):.1f} tok/s ({pc} tokens)" if pc and pd else "prefill ?"
        out.append(f"\x1b[1mserver\x1b[0m: {dec}, {pre}, finish={f.get('done_reason', '?')}")
        out.append("─" * cols)
    if s.error:
        out.append(f"\x1b[31merror: {s.error}\x1b[0m")
    room = max(3, rows - len(out) - 1)
    wrapped = [w for para in s.text.splitlines() or [""] for w in (textwrap.wrap(para, cols) or [""])]
    out.extend(wrapped[-room:])
    sys.stdout.write("\x1b[H\x1b[2J" + "\n".join(line[:cols] for line in out[: rows - 1]))
    sys.stdout.flush()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--host", default="127.0.0.1:11435", help="where `llvq serve` listens")
    ap.add_argument("--model", default="inkling2:mini")
    ap.add_argument("--prompt", default=DEFAULT_PROMPT)
    ap.add_argument("--fps", type=float, default=8.0)
    a = ap.parse_args()

    mem = Memory(a.host, a.model)
    s = Stream()
    threading.Thread(target=consume, args=(a.host, a.model, a.prompt, s), daemon=True).start()
    history: list[float] = []
    sys.stdout.write("\x1b[?25l")  # hide the cursor while drawing
    try:
        while True:
            if s.t_first is not None and not s.done:
                history.append(s.rate_now())
            draw(a.model, a.host, s, mem, history)
            if s.done:
                time.sleep(0.6)  # one more memory read after the end
                draw(a.model, a.host, s, mem, history)
                break
            time.sleep(1 / a.fps)
    except KeyboardInterrupt:
        pass
    finally:
        mem.stop.set()
        sys.stdout.write("\x1b[?25h\n")
    return 1 if s.error else 0


if __name__ == "__main__":
    sys.exit(main())
