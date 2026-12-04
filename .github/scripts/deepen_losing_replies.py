#!/usr/bin/env python3
"""Re-search second-player replies that still lost in the paired gauntlet."""
import argparse
import os
import re
import select
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BOOK = ROOT / "five-in-gravity-dec-3-2026-3-17-49-pm" / "engine" / "opening_book.txt"
POSITIONS = ("444", "434", "424", "333", "343", "344", "323", "222", "233")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ms", type=int, default=30000)
    args = parser.parse_args()

    entries = {}
    for line in BOOK.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) >= 2 and not parts[0].startswith("#"):
            key, move = parts[0], int(parts[1])
            score = int(parts[2]) if len(parts) > 2 else 0
            depth = int(parts[3]) if len(parts) > 3 else 0
            entries[key] = (move, score, depth)

    env = os.environ.copy()
    env["C5_THREADS"] = "4"
    env["C5_TT_MB"] = "64"
    proc = subprocess.Popen(
        [str(ROOT / ".gauntlet-build" / "connect5-new")],
        cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL, text=True, bufsize=1,
    )

    def command(value, timeout):
        proc.stdin.write(value + "\n")
        proc.stdin.flush()
        ready, _, _ = select.select([proc.stdout], [], [], timeout)
        if not ready:
            raise TimeoutError(f"engine timed out: {value}")
        line = proc.stdout.readline().strip()
        if not line:
            raise RuntimeError("engine closed stdout")
        return line

    try:
        if not command("READY", 10).startswith("OK READY"):
            raise RuntimeError("Dec 3 engine failed READY")
        for key in POSITIONS:
            response = command(f"GO {','.join(key)} {args.ms} 64", args.ms / 1000 + 20)
            match = re.match(r"^BESTMOVE (-?\d+) score=(-?\d+) depth=(\d+)\b", response)
            if not match:
                raise RuntimeError(f"unexpected response for {key}: {response}")
            move, score, depth = map(int, match.groups())
            if not 0 <= move < 9:
                raise RuntimeError(f"illegal move for {key}: {response}")
            entries[key] = (move, score, depth)
            print(f"DEEP_REPLY key={key} move={move} score={score} depth={depth}", flush=True)
    finally:
        if proc.poll() is None:
            try:
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
                proc.wait(timeout=2)
            except Exception:
                proc.kill()
                proc.wait(timeout=2)

    BOOK.write_text(
        "".join(f"{key} {move} {score} {depth}\n" for key, (move, score, depth) in sorted(entries.items())),
        encoding="utf-8",
    )
    print(f"DEEP_REPLY_COMPLETE entries={len(entries)} positions={len(POSITIONS)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
