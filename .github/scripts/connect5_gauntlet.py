#!/usr/bin/env python3
"""Paired 9x7 Connect-5 match: Dec 3 engine vs Nov 28 engine."""
import argparse
import hashlib
import json
import os
import re
import select
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NEW_DIR = "five-in-gravity-dec-3-2026-3-17-49-pm"
OLD_DIR = "five-in-gravity-nov-28-2026-7-08-56-pm"
OPENINGS = [
    (4, 4), (4, 3), (4, 2), (3, 3),
    (3, 4), (3, 2), (2, 2), (2, 3),
]
DIRECTIONS = ((1, 0), (0, 1), (1, 1), (1, -1))


class Engine:
    def __init__(self, binary, book):
        env = os.environ.copy()
        env["C5_THREADS"] = "4"
        env["C5_TT_MB"] = "64"
        self.proc = subprocess.Popen(
            [str(binary)], cwd=ROOT, env=env, stdin=subprocess.PIPE,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1
        )
        ready = self.command("READY", 10)
        if not ready.startswith("OK READY"):
            raise RuntimeError(f"engine failed READY handshake: {ready}")
        loaded = self.command(f"BOOKLOAD {book}", 10)
        if loaded != "OK BOOKLOADED":
            raise RuntimeError(f"engine failed to load {book}: {loaded}")

    def command(self, command, timeout_seconds):
        if self.proc.poll() is not None:
            raise RuntimeError(f"engine exited with {self.proc.returncode}")
        self.proc.stdin.write(command + "\n")
        self.proc.stdin.flush()
        ready, _, _ = select.select([self.proc.stdout], [], [], timeout_seconds)
        if not ready:
            raise TimeoutError(f"engine timed out on {command[:40]}")
        line = self.proc.stdout.readline().strip()
        if not line:
            raise RuntimeError("engine closed stdout")
        return line

    def best_move(self, moves, budget_ms):
        history = ",".join(map(str, moves)) if moves else "-"
        response = self.command(f"GO {history} {budget_ms} 64", max(10, budget_ms / 1000 + 8))
        match = re.match(r"^BESTMOVE (-?\d+)\b", response)
        if not match:
            raise RuntimeError(f"unexpected engine response: {response}")
        return int(match.group(1)), response

    def close(self):
        if self.proc.poll() is None:
            try:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.wait(timeout=2)
            except Exception:
                self.proc.kill()
                self.proc.wait(timeout=2)


def has_won(columns, player):
    for c in range(9):
        for r, value in enumerate(columns[c]):
            if value != player:
                continue
            for dc, dr in DIRECTIONS:
                ec, er = c + 4 * dc, r + 4 * dr
                if not (0 <= ec < 9 and 0 <= er < 7):
                    continue
                if all(
                    0 <= r + k * dr < len(columns[c + k * dc])
                    and columns[c + k * dc][r + k * dr] == player
                    for k in range(5)
                ):
                    return True
    return False


def play_game(budget_ms, pair_number, opening, new_starts, binaries):
    columns = [[] for _ in range(9)]
    moves = []
    for ply, col in enumerate(opening):
        player = ply & 1
        columns[col].append(player)
        moves.append(col)
    if has_won(columns, 0) or has_won(columns, 1):
        raise ValueError(f"terminal opening prefix: {opening}")

    assignment = {0: "new" if new_starts else "old", 1: "old" if new_starts else "new"}
    engines = {}
    detail = None
    winner = None
    error_engine = None
    move_details = []
    try:
        for kind in ("new", "old"):
            engines[kind] = Engine(binaries[kind]["binary"], binaries[kind]["book"])
        while len(moves) < 63:
            player = len(moves) & 1
            kind = assignment[player]
            try:
                col, detail = engines[kind].best_move(moves, budget_ms)
            except Exception as exc:
                error_engine = kind
                detail = f"{type(exc).__name__}: {exc}"
                winner = assignment[player ^ 1]
                break
            move_details.append({"ply": len(moves), "engine": kind, "player": player, "move": col, "response": detail})
            if not 0 <= col < 9 or len(columns[col]) >= 7:
                error_engine = kind
                detail = f"illegal column {col}: {detail}"
                winner = assignment[player ^ 1]
                break
            columns[col].append(player)
            moves.append(col)
            if has_won(columns, player):
                winner = kind
                break
        outcome = "draw" if winner is None else ("new" if winner == "new" else "old")
        return {
            "budget_ms": budget_ms, "pair": pair_number, "opening": list(opening),
            "new_starts": new_starts, "result": outcome, "winner": winner,
            "plies": len(moves), "moves": moves, "error_engine": error_engine,
            "detail": detail, "move_details": move_details,
        }
    finally:
        for engine in engines.values():
            engine.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--budgets", nargs="+", type=int, default=[250, 400])
    parser.add_argument("--output", default="gauntlet-results.json")
    args = parser.parse_args()
    binaries = {
        "new": {
            "binary": ROOT / ".gauntlet-build" / "connect5-new",
            "book": f"{NEW_DIR}/engine/opening_book.txt",
        },
        "old": {
            "binary": ROOT / ".gauntlet-build" / "connect5-old",
            "book": f"{OLD_DIR}/engine/opening_book.txt",
        },
    }
    book_path = ROOT / NEW_DIR / "engine" / "opening_book.txt"
    book_lines = [line for line in book_path.read_text(encoding="utf-8").splitlines() if line.strip() and not line.startswith("#")]
    book_sha256 = hashlib.sha256(book_path.read_bytes()).hexdigest()
    reply_keys = {"444", "434", "424", "333", "344", "323", "224", "233"}
    deepened_replies = {
        line.split()[0]: line.split()[1:]
        for line in book_lines
        if line.split()[0] in reply_keys
    }
    report = {
        "new_version": NEW_DIR, "opponent_version": OLD_DIR,
        "new_book_entries": len(book_lines), "new_book_sha256": book_sha256,
        "deepened_second_player_replies": deepened_replies,
        "match_config": {
            "threads": 4, "tt_mb": 64, "budgets_ms": args.budgets,
            "paired_openings": [list(opening) for opening in OPENINGS],
        },
        "results": [],
    }
    print(f"NEW_BOOK entries={len(book_lines)} sha256={book_sha256}", flush=True)
    print("SECOND_PLAYER_BOOK " + json.dumps(deepened_replies, sort_keys=True), flush=True)
    output = ROOT / args.output
    failed = False

    for budget in args.budgets:
        games = []
        for pair, opening in enumerate(OPENINGS, start=1):
            for new_starts in (True, False):
                game = play_game(budget, pair, opening, new_starts, binaries)
                games.append(game)
                report["results"].append(game)
                output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
                side = "first" if new_starts else "second"
                print(
                    f"{budget}ms pair {pair}/8 opening {''.join(map(str, opening))}: "
                    f"new={side}, result={game['result']}, plies={game['plies']}, "
                    f"moves={','.join(map(str, game['moves']))}",
                    flush=True,
                )
                trace = ";".join(
                    f"{m['engine']}@{m['ply']}={m['move']}[{m['response']}]" 
                    for m in game["move_details"][:12]
                )
                print(f"TRACE {budget}ms pair {pair}: {trace}", flush=True)
        wins = sum(g["result"] == "new" for g in games)
        draws = sum(g["result"] == "draw" for g in games)
        losses = sum(g["result"] == "old" for g in games)
        print(f"SUMMARY {budget}ms: {wins} wins, {draws} draws, {losses} losses", flush=True)
        if wins != 16 or draws != 0 or losses != 0:
            print(f"FAILED 16/16 win target at {budget}ms", flush=True)
            failed = True
    if failed:
        print("The 16/16 win target was missed at one or more budgets.", flush=True)
        return 1
    print("PERFECT_SWEEP: Dec 3 engine won all 16 paired games at every budget.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
