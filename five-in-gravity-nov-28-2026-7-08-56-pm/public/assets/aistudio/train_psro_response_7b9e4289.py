#!/usr/bin/env python3
"""Train a separate best-response challenger against a PSRO meta-strategy."""
from __future__ import annotations

import argparse
import json
import random
import time
import sys
from pathlib import Path

# Allow direct execution from the project root or this subdirectory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from gravity_brain import X, O, W, H, CELL_COUNT, Position, NtupleModel, apply_move, choose_training_move
from train_ai import STYLES, td_lambda_targets, scripted_move


def _load_opponents(meta_path: Path):
    data = json.loads(meta_path.read_text(encoding="utf-8"))
    pop = data.get("population")
    weights = data.get("column_strategy")
    if not isinstance(pop, list) or not isinstance(weights, list) or len(pop) != len(weights) or not pop:
        raise ValueError("meta file is missing a matching population/column_strategy")
    if any(float(w) < 0 for w in weights) or sum(weights) <= 0:
        raise ValueError("invalid meta-strategy weights")
    normalized = [float(w) / sum(weights) for w in weights]
    opponents = []
    for item in pop:
        if item.get("kind") == "model":
            path = Path(item["path"])
            if not path.exists():
                raise FileNotFoundError(f"population checkpoint missing: {path}")
            opponents.append(("model", NtupleModel.load(path)))
        elif item.get("kind") == "scripted" and item.get("style") in STYLES:
            opponents.append(("scripted", item["style"]))
        else:
            raise ValueError(f"invalid policy manifest item: {item}")
    return data, opponents, normalized


def _opponent_move(opponent, pos: Position, rng: random.Random) -> int:
    kind, policy = opponent
    if kind == "model":
        return choose_training_move(pos, policy, rng, epsilon=0.0)
    return scripted_move(pos, policy, rng)


def train_response(meta_path: Path, init_path: Path, out_path: Path, games: int,
                   seed: int = 20261128, alpha: float = 0.0003, epsilon: float = 0.10,
                   save_every: int = 25) -> dict:
    meta, opponents, weights = _load_opponents(meta_path)
    model = NtupleModel.load(init_path)
    target = model.clone()
    rng = random.Random(seed)
    wins = losses = draws = 0
    td_updates = 0
    loss_sum = 0.0
    start = time.perf_counter()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    target_path = out_path.with_suffix(".target.bin")

    for game_index in range(games):
        opponent_index = rng.choices(range(len(opponents)), weights=weights, k=1)[0]
        opponent = opponents[opponent_index]
        learner_side = X if game_index % 2 == 0 else O
        pos = Position(0, 0, (0,) * W, X, 0, 0)
        trajectory = []
        while not pos.winner and pos.ply < CELL_COUNT:
            if pos.side == learner_side:
                col = choose_training_move(pos, model, rng, epsilon=epsilon)
                pos = apply_move(pos, col)
                trajectory.append(pos)
            else:
                col = _opponent_move(opponent, pos, rng)
                pos = apply_move(pos, col)

        if not pos.winner:
            terminal = 0.0
            draws += 1
        elif pos.winner == learner_side:
            terminal = 1.0
            wins += 1
        else:
            terminal = -1.0
            losses += 1

        targets = td_lambda_targets(trajectory, learner_side, terminal, target, lam=0.70, n_steps=5)
        for state, target_value in zip(trajectory, targets):
            loss_sum += model.update_afterstate(state, learner_side, target_value, alpha=alpha)
            td_updates += 1
        model.trained_games += 1
        model.training_steps += len(trajectory)
        if (game_index + 1) % 16 == 0:
            target.ema_from(model, tau=0.12)
        if (game_index + 1) % save_every == 0 or game_index + 1 == games:
            model.save(out_path)
            target.save(target_path)

    report = {
        "schema": "connect5-psro-best-response-training-v1",
        "source_meta": str(meta_path),
        "init_model": str(init_path),
        "output_model": str(out_path),
        "games": games,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "score": (wins + 0.5 * draws) / max(1, games),
        "td_updates": td_updates,
        "mean_td_loss": loss_sum / max(1, td_updates),
        "opponent_mix": [
            {"id": meta["population"][i]["id"], "kind": meta["population"][i]["kind"],
             "weight": weights[i]}
            for i in range(len(opponents))
        ],
        "seconds": round(time.perf_counter() - start, 2),
        "promotion": "NOT_PROMOTED; evaluate this challenger in a new PSRO tournament first",
    }
    report_path = out_path.with_suffix(".report.json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Train one PSRO response-oracle candidate")
    parser.add_argument("--meta", type=Path, default=Path("models/league/psro/psro_meta.json"))
    parser.add_argument("--init", type=Path, default=Path("models/gravity_ntuple.bin"))
    parser.add_argument("--out", type=Path, default=Path("models/league/psro/response_candidate.bin"))
    parser.add_argument("--games", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261128)
    parser.add_argument("--alpha", type=float, default=0.0003)
    parser.add_argument("--epsilon", type=float, default=0.10)
    parser.add_argument("--save-every", type=int, default=25)
    args = parser.parse_args()
    if args.games < 1 or args.save_every < 1:
        parser.error("games and save-every must be positive")
    train_response(args.meta, args.init, args.out, args.games, args.seed,
                   args.alpha, args.epsilon, args.save_every)


if __name__ == "__main__":
    main()
