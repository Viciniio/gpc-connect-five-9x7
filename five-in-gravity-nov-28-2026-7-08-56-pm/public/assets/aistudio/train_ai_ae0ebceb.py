#!/usr/bin/env python3
"""Resumable, open-ended gravity N-tuple TD(lambda) training.

No opening books, human-game data, DFPN, MCTS, or game solver.  Training can run
until Ctrl+C; candidate/target/RNG state are checkpointed atomically.  A candidate
never replaces the playable champion without a paired-colour league gate.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
import time
from pathlib import Path

from gravity_brain import (
    X, O, W, H, CELL_COUNT, Position, NtupleModel,
    apply_move, legal_columns, winning_columns, strategic_heuristic,
    choose_training_move,
)
from gravity_search import choose_move as choose_adversarial_move

STYLES = ("attacker", "defender", "resource", "counter", "chaos")
CHECKPOINT_VERSION = 4


def _active_window_counts(pos: Position, player: int) -> tuple[int, int, int]:
    own = pos.stones(player)
    opp = pos.stones(O if player == X else X)
    active2 = active3 = direct4 = 0
    from gravity_brain import WINDOWS, cell_coord
    for win in WINDOWS:
        oc = ec = 0
        missing_by_col: dict[int, list[int]] = {}
        for p in win:
            bit = 1 << p
            if own & bit:
                oc += 1
            elif opp & bit:
                ec += 1
            else:
                c, r = cell_coord(p)
                missing_by_col.setdefault(c, []).append(r)
        if ec:
            continue
        drops = sum(max(0, max(rows) - pos.heights[c] + 1)
                    for c, rows in missing_by_col.items())
        if oc == 2 and drops <= 3:
            active2 += 1
        elif oc == 3 and drops <= 3:
            active3 += 1
        elif oc == 4 and any(pos.heights[c] in rows for c, rows in missing_by_col.items()):
            direct4 += 1
    return active2, active3, direct4


def scripted_move(pos: Position, style: str, rng: random.Random) -> int:
    """Diverse legal opponents with exact immediate tactical checks."""
    legal = legal_columns(pos)
    mover = pos.side
    opp = O if mover == X else X
    wins = winning_columns(pos, mover)
    if wins:
        return rng.choice(wins)
    opp_wins = winning_columns(pos, opp)
    if len(opp_wins) == 1:
        return opp_wins[0]

    scored: list[tuple[float, int]] = []
    for col in legal:
        after = apply_move(pos, col)
        if after.winner == mover:
            return col
        opp_wins_after = winning_columns(after, opp)
        own_wins_after = winning_columns(after, mover)
        if opp_wins_after:
            score = -2.0 - 0.03 * len(opp_wins_after)
        elif len(own_wins_after) >= 2:
            score = 2.0
        else:
            own2, own3, own4 = _active_window_counts(after, mover)
            opp2, opp3, opp4 = _active_window_counts(after, opp)
            base = strategic_heuristic(after, mover)
            center = 1.0 - abs(col - 4) / 4.0
            if style == "attacker":
                score = base + 0.025 * own3 + 0.08 * own4 + 0.004 * own2
            elif style == "defender":
                score = base - 0.025 * opp3 - 0.08 * opp4 - 0.003 * opp2
            elif style == "resource":
                score = base + 0.025 * center + 0.003 * (H - after.heights[col])
            elif style == "counter":
                score = base + 0.035 * own3 - 0.03 * opp3 + 0.055 * (own4 - opp4)
            else:
                score = base + rng.uniform(-0.22, 0.22)
        scored.append((score, col))
    best = max(v for v, _ in scored)
    tied = [c for v, c in scored if v >= best - 1e-8]
    return rng.choice(tied)


def td_lambda_targets(states: list[Position], perspective: int, terminal: float,
                      target_model: NtupleModel, lam: float = 0.70,
                      n_steps: int = 5) -> list[float]:
    """Truncated lambda-return over this player's own afterstates.

    Samples are two plies apart (opponent move, then this player's next move).
    Intermediate rewards are zero.  The terminal outcome is from perspective's view.
    """
    if not states:
        return []
    values = [target_model.value(s, perspective) for s in states]
    out: list[float] = []
    for t in range(len(states)):
        remaining = 1.0
        result = 0.0
        for n in range(1, n_steps + 1):
            j = t + n
            estimate = values[j] if j < len(states) else terminal
            # The n-step endpoint receives all remaining probability mass.
            if n == n_steps or j >= len(states):
                result += remaining * estimate
                break
            weight = (1.0 - lam) * (lam ** (n - 1))
            result += weight * estimate
            remaining -= weight
        out.append(max(-1.0, min(1.0, result)))
    return out


def _play_game(online: NtupleModel, target: NtupleModel, champion: NtupleModel,
               archives: list[NtupleModel], rng: random.Random, epsilon: float,
               game_no: int, plateau_evals: int, exploration_level: int,
               native_engine=None):
    """Candidate plays a diversified opponent mixture; returns learner trajectories."""
    pos = Position(0, 0, (0,) * W, X, 0, 0)
    roll = rng.random()
    # More stagnation increases adversarial diversity and exploration, rather than
    # simply repeating the same self-play distribution indefinitely.
    if exploration_level >= 3:
        mix = (0.10, 0.15, 0.15, 0.30, 0.30)
    elif exploration_level >= 1 or plateau_evals >= 3:
        mix = (0.18, 0.18, 0.18, 0.24, 0.22)
    else:
        mix = (0.25, 0.22, 0.13, 0.15, 0.25)
    t_self = mix[0]
    t_champion = t_self + mix[1]
    t_archive = t_champion + mix[2]
    t_adversarial = t_archive + mix[3]
    if roll < t_self:
        matchup = "self"
        learner_sides = {X, O}
        opponent_model = None
        opponent_style = None
    elif roll < t_champion:
        matchup = "champion"
        learner_side = X if game_no % 2 else O
        learner_sides = {learner_side}
        opponent_model = champion
        opponent_style = None
    elif roll < t_archive and archives:
        matchup = "archive"
        learner_side = X if game_no % 2 else O
        learner_sides = {learner_side}
        opponent_model = rng.choice(archives)
        opponent_style = None
    elif roll < t_adversarial:
        matchup = "adversarial"
        learner_side = X if game_no % 2 else O
        learner_sides = {learner_side}
        opponent_model = champion
        opponent_style = None
    else:
        matchup = "scripted"
        learner_side = X if game_no % 2 else O
        learner_sides = {learner_side}
        opponent_model = None
        # Rotate and randomly mix styles so the learner does not see a fixed cycle.
        opponent_style = STYLES[(game_no + rng.randrange(len(STYLES))) % len(STYLES)]

    trajectories: dict[int, list[Position]] = {X: [], O: []}
    while not pos.winner and pos.ply < CELL_COUNT:
        side = pos.side
        if side in learner_sides:
            col = choose_training_move(pos, online, rng, epsilon=epsilon)
        elif matchup in ("champion", "archive"):
            col = choose_training_move(pos, opponent_model, rng, epsilon=0.0)
        elif matchup == "adversarial":
            # Prefer the native C++ champion searcher (same frozen champion weights).
            # Keep the portable Python search as a safe fallback on machines without g++.
            if native_engine is not None and native_engine.status().get("available"):
                col = native_engine.choose_move(pos, opponent_model, time_budget=0.12)["move"]
            else:
                col = choose_adversarial_move(pos, opponent_model, time_budget=0.12)["move"]
        else:
            col = scripted_move(pos, opponent_style or "counter", rng)
        pos = apply_move(pos, col)
        if side in learner_sides:
            trajectories[side].append(pos)
    return pos.winner, trajectories, matchup


def _sample_stats(outcomes: list[float]) -> dict:
    n = len(outcomes)
    mean = sum(outcomes) / max(1, n)
    if n > 1:
        variance = sum((x - mean) ** 2 for x in outcomes) / (n - 1)
        se = math.sqrt(variance / n)
    else:
        se = 0.5
    # One-sided 90% lower confidence bound; a conservative promotion guard,
    # not a claim about professional-human strength.
    lower90 = mean - 1.645 * se
    return {"games": n, "score": mean, "se": se, "lower90": lower90}


def evaluate_match(a: NtupleModel, b: NtupleModel, games: int, seed: int) -> dict:
    """Paired-colour full-game candidate-vs-champion evaluation."""
    rng = random.Random(seed)
    outcomes: list[float] = []
    wins = losses = draws = x_points = o_points = 0.0
    for i in range(games):
        a_side = X if i % 2 == 0 else O
        pos = Position(0, 0, (0,) * W, X, 0, 0)
        while not pos.winner and pos.ply < CELL_COUNT:
            side = pos.side
            model = a if side == a_side else b
            col = choose_training_move(pos, model, rng, epsilon=0.0)
            pos = apply_move(pos, col)
        if not pos.winner:
            outcome = 0.5
            draws += 1
        elif pos.winner == a_side:
            outcome = 1.0
            wins += 1
        else:
            outcome = 0.0
            losses += 1
        outcomes.append(outcome)
        if a_side == X:
            x_points += outcome
        else:
            o_points += outcome
    stats = _sample_stats(outcomes)
    stats.update({
        "a_wins": int(wins), "b_wins": int(losses), "draws": int(draws),
        "x_score": x_points / max(1, sum(1 for i in range(games) if i % 2 == 0)),
        "o_score": o_points / max(1, sum(1 for i in range(games) if i % 2 == 1)),
    })
    return stats


def evaluate_scripted(model: NtupleModel, style: str, games: int, seed: int) -> dict:
    rng = random.Random(seed)
    outcomes: list[float] = []
    wins = losses = draws = 0
    for i in range(games):
        learner_side = X if i % 2 == 0 else O
        pos = Position(0, 0, (0,) * W, X, 0, 0)
        while not pos.winner and pos.ply < CELL_COUNT:
            if pos.side == learner_side:
                col = choose_training_move(pos, model, rng, epsilon=0.0)
            else:
                col = scripted_move(pos, style, rng)
            pos = apply_move(pos, col)
        if not pos.winner:
            outcomes.append(0.5); draws += 1
        elif pos.winner == learner_side:
            outcomes.append(1.0); wins += 1
        else:
            outcomes.append(0.0); losses += 1
    result = _sample_stats(outcomes)
    result.update({"wins": wins, "losses": losses, "draws": draws})
    return result


def _compatible_model(path: Path) -> bool:
    if not path.exists():
        return False
    from gravity_brain import MODEL_HEADER, MODEL_MAGIC, _PATTERN_SIG, TUPLE_SIZE
    try:
        model = NtupleModel.load(path)
        expected_bytes = MODEL_HEADER.size + 8 + len(model.weights) * 4
        if path.stat().st_size != expected_bytes:
            return False
        with path.open("rb") as f:
            header = f.read(MODEL_HEADER.size)
        magic, board_w, board_h, count, tuple_size, signature = MODEL_HEADER.unpack(header)
        return (magic == MODEL_MAGIC and board_w == W and board_h == H and
                count == model.pattern_count and tuple_size == TUPLE_SIZE and
                signature == _PATTERN_SIG)
    except Exception:
        return False


def _to_lists(value):
    if isinstance(value, tuple):
        return [_to_lists(v) for v in value]
    if isinstance(value, list):
        return [_to_lists(v) for v in value]
    return value


def _to_tuples(value):
    if isinstance(value, list):
        return tuple(_to_tuples(v) for v in value)
    return value


def _atomic_json(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    tmp.replace(path)


def _archive_champion(champion_path: Path, archive_dir: Path, games: int) -> None:
    archive_dir.mkdir(parents=True, exist_ok=True)
    target = archive_dir / f"champion_g{games}.bin"
    if champion_path.exists() and not target.exists():
        shutil.copy2(champion_path, target)
    files = sorted(archive_dir.glob("champion_g*.bin"), key=lambda p: p.stat().st_mtime, reverse=True)
    for old in files[4:]:
        old.unlink(missing_ok=True)


def _archive_stalled_candidate(model: NtupleModel, archive_dir: Path) -> None:
    archive_dir.mkdir(parents=True, exist_ok=True)
    target = archive_dir / f"challenger_g{model.trained_games}.bin"
    if not target.exists():
        model.save(target)
    files = sorted(archive_dir.glob("challenger_g*.bin"), key=lambda p: p.stat().st_mtime, reverse=True)
    for old in files[3:]:
        old.unlink(missing_ok=True)


def _load_archives(archive_dir: Path, limit: int = 2) -> list[NtupleModel]:
    if not archive_dir.exists():
        return []
    files = sorted([*archive_dir.glob("champion_g*.bin"),
                    *archive_dir.glob("challenger_g*.bin")],
                   key=lambda p: p.stat().st_mtime, reverse=True)
    models = []
    for path in files[:limit]:
        if _compatible_model(path):
            models.append(NtupleModel.load(path))
    return models


def train(games: int, seed: int, model_path: Path, report_every: int = 100,
          league_every: int = 1000, alpha: float = 0.0003, epsilon: float = 0.10,
          eval_games: int = 160, save_every: int = 25, fresh: bool = False) -> None:
    league_dir = model_path.parent / "league"
    archive_dir = league_dir / "archive"
    league_dir.mkdir(parents=True, exist_ok=True)
    champion_path = league_dir / "champion.bin"
    previous_path = league_dir / "previous.bin"
    candidate_path = league_dir / "candidate.bin"
    target_path = league_dir / "candidate_target.bin"
    state_path = league_dir / "trainer_state.json"
    metrics_path = league_dir / "training_metrics_v1_5.csv"
    league_metrics_path = league_dir / "league_metrics.csv"

    if fresh:
        candidate_path.unlink(missing_ok=True)
        target_path.unlink(missing_ok=True)
        state_path.unlink(missing_ok=True)

    # Load only champion + candidate + target + at most two archived opponents.
    if _compatible_model(champion_path):
        champion = NtupleModel.load(champion_path)
    elif _compatible_model(model_path):
        champion = NtupleModel.load(model_path)
        champion.save(champion_path)
    else:
        champion = NtupleModel()
        champion.save(champion_path)
        champion.save(model_path)

    # Seed the initial opponent league with the supplied historical checkpoint once.
    if not list(archive_dir.glob("champion_g*.bin")) and _compatible_model(previous_path):
        previous_model = NtupleModel.load(previous_path)
        archive_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(previous_path, archive_dir / f"champion_g{previous_model.trained_games}.bin")

    if _compatible_model(candidate_path):
        model = NtupleModel.load(candidate_path)
    else:
        model = champion.clone()
        model.save(candidate_path)
    if _compatible_model(target_path):
        loaded_target = NtupleModel.load(target_path)
        generation_gap = model.trained_games - loaded_target.trained_games
        if 0 <= generation_gap < 16:
            target = loaded_target
        else:
            # Recover safely from a stale target checkpoint.
            target = model.clone()
            target.save(target_path)
    else:
        target = model.clone()
        target.save(target_path)

    archives = _load_archives(archive_dir, limit=2)
    from gravity_native import NativeEngine
    native_engine = NativeEngine(Path(__file__).resolve().parent, champion_path)
    native_ready = native_engine.start()
    print(
        "Adversarial sparring backend: " +
        ("native C++ champion search" if native_ready else "Python search fallback"),
        flush=True,
    )
    rng = random.Random(seed)
    plateau_evals = 0
    exploration_level = 0
    generation = 0
    if not fresh and state_path.exists() and candidate_path.exists():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
            if (state.get("version") == CHECKPOINT_VERSION and
                    state.get("candidate_games") == model.trained_games and
                    state.get("rng_state")):
                rng.setstate(_to_tuples(state["rng_state"]))
                plateau_evals = int(state.get("plateau_evals", 0))
                exploration_level = int(state.get("exploration_level", 0))
                generation = int(state.get("generation", 0))
                print(f"RESUME: candidate_games={model.trained_games}, plateau_evals={plateau_evals}, generation={generation}", flush=True)
        except Exception as exc:
            print(f"Checkpoint state could not be restored; continuing with fresh RNG ({exc})", flush=True)

    csv_exists = metrics_path.exists() and metrics_path.stat().st_size > 0
    metrics_file = metrics_path.open("a", newline="", encoding="utf-8")
    metrics_writer = csv.DictWriter(metrics_file, fieldnames=[
        "candidate_games", "session_games", "x_wins", "o_wins", "draws", "score_x",
        "td_mse", "matchup_self", "matchup_champion", "matchup_archive",
        "matchup_adversarial", "matchup_scripted", "epsilon", "elapsed_seconds"
    ])
    if not csv_exists:
        metrics_writer.writeheader(); metrics_file.flush()

    league_exists = league_metrics_path.exists() and league_metrics_path.stat().st_size > 0
    league_file = league_metrics_path.open("a", newline="", encoding="utf-8")
    league_writer = csv.DictWriter(league_file, fieldnames=[
        "candidate_games", "opponent", "games", "score", "lower90", "wins", "losses", "draws", "promoted"
    ])
    if not league_exists:
        league_writer.writeheader(); league_file.flush()

    session_start = time.perf_counter()
    local_no = 0
    wins_x = wins_o = draws = 0
    loss_sum = 0.0
    td_updates = 0
    matchups = {"self": 0, "champion": 0, "archive": 0, "adversarial": 0, "scripted": 0}
    best_generation = champion.trained_games

    def checkpoint(reason: str) -> None:
        # Checkpoint frequency does not update or otherwise alter the target network.
        model.save(candidate_path)
        target.save(target_path)
        _atomic_json(state_path, {
            "version": CHECKPOINT_VERSION,
            "candidate_games": model.trained_games,
            "plateau_evals": plateau_evals,
            "exploration_level": exploration_level,
            "generation": generation,
            "rng_state": _to_lists(rng.getstate()),
            "epsilon_base": epsilon,
            "alpha": alpha,
            "reason": reason,
            "saved_unix": time.time(),
        })
        print(f"CHECKPOINT: candidate_games={model.trained_games} reason={reason}", flush=True)

    print("TRAINING MODE: unlimited" if games == 0 else f"TRAINING MODE: {games} games", flush=True)
    print(f"Champion={champion.trained_games} candidate={model.trained_games}; checkpoint every {save_every}; league every {league_every}", flush=True)
    print("Press Ctrl+C to save safely and stop. Restarting resumes candidate, target network and RNG.", flush=True)

    try:
        while games == 0 or local_no < games:
            local_no += 1
            global_game = model.trained_games + 1
            adaptive_stage = max(exploration_level, plateau_evals // 2)
            adaptive_epsilon = min(0.24, epsilon + 0.025 * adaptive_stage)
            result, trajectories, matchup = _play_game(
                model, target, champion, archives, rng,
                epsilon=adaptive_epsilon, game_no=global_game,
                plateau_evals=plateau_evals, exploration_level=exploration_level,
                native_engine=native_engine)
            matchups[matchup] += 1
            if result == X:
                wins_x += 1
            elif result == O:
                wins_o += 1
            else:
                draws += 1

            for side in (X, O):
                states = trajectories[side]
                if not states:
                    continue
                terminal = 0.0 if result == 0 else (1.0 if result == side else -1.0)
                targets = td_lambda_targets(states, side, terminal, target,
                                            lam=0.70, n_steps=5)
                for state_pos, target_value in zip(states, targets):
                    loss_sum += model.update_afterstate(
                        state_pos, side, target_value, alpha=alpha)
                    td_updates += 1

            model.trained_games += 1
            model.training_steps += sum(len(v) for v in trajectories.values())
            if global_game % 16 == 0:
                target.ema_from(model, tau=0.12)

            should_checkpoint = (local_no % save_every == 0 or
                                 (games > 0 and local_no == games))
            should_report = (local_no % report_every == 0 or
                             (games > 0 and local_no == games))
            should_league = (local_no % league_every == 0 or
                             (games > 0 and local_no == games))

            if should_checkpoint:
                checkpoint("periodic")

            if should_report:
                elapsed = time.perf_counter() - session_start
                total = max(1, local_no)
                td_mse = loss_sum / max(1, td_updates)
                print(
                    f"PROGRESS session={local_no}/{games if games else 'AUTO'} total={model.trained_games} "
                    f"X={wins_x} O={wins_o} D={draws} scoreX={(wins_x + 0.5 * draws)/total:.3f} "
                    f"TD_MSE={td_mse:.5f} epsilon={adaptive_epsilon:.3f} "
                    f"matchups={matchups} elapsed={elapsed:.1f}s",
                    flush=True,
                )
                metrics_writer.writerow({
                    "candidate_games": model.trained_games,
                    "session_games": local_no,
                    "x_wins": wins_x, "o_wins": wins_o, "draws": draws,
                    "score_x": round((wins_x + 0.5 * draws) / total, 6),
                    "td_mse": round(td_mse, 7),
                    "matchup_self": matchups["self"],
                    "matchup_champion": matchups["champion"],
                    "matchup_archive": matchups["archive"],
                    "matchup_adversarial": matchups["adversarial"],
                    "matchup_scripted": matchups["scripted"],
                    "epsilon": round(adaptive_epsilon, 4),
                    "elapsed_seconds": round(elapsed, 2),
                })
                metrics_file.flush()

            if should_league:
                checkpoint("pre-league")
                match = evaluate_match(model, champion, max(8, eval_games),
                                       seed + model.trained_games * 17 + generation)
                print(f"LEAGUE candidate vs champion: {match}", flush=True)
                style_results = {}
                for style_index, style in enumerate(STYLES):
                    style_results[style] = evaluate_scripted(
                        model, style, 12, seed + model.trained_games * 31 + style_index * 1009)
                    print(f"LEAGUE candidate vs {style}: {style_results[style]}", flush=True)

                # Promotion is deliberately conservative. Balanced colours, a score
                # floor and a one-sided confidence bound are all required. Style tests
                # block catastrophic regressions, but are not treated as pro-strength evidence.
                style_floor = min(v["score"] for v in style_results.values())
                promoted = (match["score"] >= 0.54 and match["lower90"] > 0.50 and
                            match["x_score"] >= 0.44 and match["o_score"] >= 0.44 and
                            style_floor >= 0.25)
                league_writer.writerow({
                    "candidate_games": model.trained_games,
                    "opponent": "champion_paired_colours",
                    "games": match["games"], "score": round(match["score"], 5),
                    "lower90": round(match["lower90"], 5),
                    "wins": match["a_wins"], "losses": match["b_wins"],
                    "draws": match["draws"], "promoted": promoted,
                })
                for style, stats in style_results.items():
                    league_writer.writerow({
                        "candidate_games": model.trained_games, "opponent": style,
                        "games": stats["games"], "score": round(stats["score"], 5),
                        "lower90": round(stats["lower90"], 5),
                        "wins": stats["wins"], "losses": stats["losses"],
                        "draws": stats["draws"], "promoted": promoted,
                    })
                league_file.flush()

                if promoted:
                    old_games = champion.trained_games
                    shutil.copy2(champion_path, previous_path)
                    _archive_champion(champion_path, archive_dir, old_games)
                    model.save(champion_path)
                    model.save(model_path)
                    champion = model.clone()
                    target = model.clone()
                    native_engine.close()
                    native_ready = native_engine.start()
                    print("Adversarial sparring backend refreshed after champion promotion: " +
                          ("native C++" if native_ready else "Python fallback"), flush=True)
                    archives = _load_archives(archive_dir, limit=2)
                    plateau_evals = 0
                    exploration_level = 0
                    generation += 1
                    best_generation = model.trained_games
                    print("LEAGUE: PROMOTED — new champion accepted and playable model updated", flush=True)
                else:
                    plateau_evals += 1
                    champion.save(model_path)
                    if plateau_evals >= 4:
                        # Preserve the stalled branch as a future opponent, then
                        # restart exploration from the champion with a higher
                        # exploration level. This avoids endlessly reinforcing a
                        # weak local policy while keeping the branch for league play.
                        stalled_games = model.trained_games
                        _archive_stalled_candidate(model, archive_dir)
                        model = champion.clone()
                        model.trained_games = stalled_games
                        model.training_steps = max(model.training_steps, target.training_steps)
                        target = model.clone()
                        archives = _load_archives(archive_dir, limit=2)
                        exploration_level = min(6, exploration_level + 1)
                        plateau_evals = 0
                        print(
                            f"LEAGUE: PLATEAU RESET — archived challenger at {stalled_games}; "
                            f"restarted from champion with exploration_level={exploration_level}",
                            flush=True,
                        )
                    else:
                        print(
                            f"LEAGUE: retained champion; candidate continues. "
                            f"plateau_evals={plateau_evals}, exploration_level={exploration_level}, "
                            f"next_epsilon_adaptation={min(0.24, epsilon + 0.025 * max(exploration_level, (plateau_evals + 1) // 2)):.3f}",
                            flush=True,
                        )
                checkpoint("post-league")

        print("Requested training batch completed.", flush=True)
    except KeyboardInterrupt:
        print("\nSTOP requested: saving candidate, target and RNG state safely...", flush=True)
        checkpoint("keyboard_interrupt")
    finally:
        metrics_file.close()
        league_file.close()
        native_engine.close()

    # The playable path always points at the champion, never at an unaccepted candidate.
    champion = NtupleModel.load(champion_path)
    champion.save(model_path)
    print(
        f"TRAINING EXIT. candidate_games={model.trained_games}; champion_games={champion.trained_games}; "
        f"candidate={candidate_path}; champion={model_path}; next run resumes automatically.",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Open-ended gravity N-tuple TD(lambda) training")
    ap.add_argument("--games", type=int, default=0,
                    help="games to train; 0 means continuous until Ctrl+C")
    ap.add_argument("--seed", type=int, default=20261125)
    ap.add_argument("--model", type=Path, default=Path("models/gravity_ntuple.bin"))
    ap.add_argument("--report-every", type=int, default=100)
    ap.add_argument("--save-every", type=int, default=25)
    ap.add_argument("--league-every", type=int, default=1000)
    ap.add_argument("--alpha", type=float, default=0.0003)
    ap.add_argument("--epsilon", type=float, default=0.10)
    ap.add_argument("--eval-games", type=int, default=160)
    ap.add_argument("--fresh", action="store_true",
                    help="discard unfinished candidate and restart training from champion")
    args = ap.parse_args()
    if args.games < 0:
        ap.error("--games must be zero (continuous) or positive")
    if not 0.0 < args.alpha <= 0.01:
        ap.error("--alpha must be in (0, 0.01]")
    if not 0.0 <= args.epsilon <= 0.5:
        ap.error("--epsilon must be in [0, 0.5]")
    train(args.games, args.seed, args.model, max(1, args.report_every),
          max(1, args.league_every), args.alpha, args.epsilon,
          max(8, args.eval_games), max(1, args.save_every), args.fresh)


if __name__ == "__main__":
    main()
