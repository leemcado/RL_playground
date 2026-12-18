"""Check seat balance, actual checkpoint identity, resets and league scoring."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
from candidate_league import (
    Population,
    load_candidates,
    load_players,
    record_game,
    seat_order,
    summarize,
)
from pydantic import ValidationError

from cell_arena import ActionSpec, Observation
from cell_arena.agent import Agent
from cell_arena.play import BattleArena


class Still(Agent):
    action_spec = ActionSpec(mode="continuous")

    def act(self, obs: Observation) -> np.ndarray:
        return np.zeros((obs.batch_size, 3), dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--population", type=Path)
    parser.add_argument("--seed", type=int, default=29999)
    args = parser.parse_args()
    torch.set_num_threads(1)
    root = args.candidate_dir.resolve()
    candidates = load_candidates(root, args.population)
    if args.population is not None:
        specified = Population.model_validate_json(args.population.read_text(encoding="utf-8"))
        assert tuple(candidate.id for candidate in candidates) == tuple(member.id for member in specified.members)
        assert tuple(candidate.weights for candidate in candidates) == tuple(root / member.weights
                                                                            for member in specified.members)
        for invalid in (specified.members[:-1], specified.members[:-1] + specified.members[:1]):
            try:
                Population(members=invalid)
            except ValidationError:
                continue
            raise AssertionError("An incomplete or duplicate-ID population was accepted")
        print("PASS supplied roster is honored; incomplete and duplicate-ID rosters are rejected", flush=True)
    names = tuple(candidate.id for candidate in candidates)
    orders = [seat_order(candidates, args.seed, rotation) for rotation in range(8)]
    for seat in range(8):
        assert {order[seat] for order in orders} == set(names), f"Unbalanced seat {seat}"
    assert len(set(orders)) == 8
    print("PASS each candidate occupies every seat exactly once", flush=True)

    players = load_players(candidates)
    order = orders[3]
    first = record_game(BattleArena([players[name] for name in order], seed=args.seed, max_steps=2), args.seed, 3)
    assert first.seats == order, "Candidate names were merged or assigned to the wrong checkpoint"
    assert set(first.scores) == set(names)
    repeated = record_game(BattleArena([players[name] for name in order], seed=args.seed, max_steps=2), args.seed, 3)
    assert first.status == repeated.status
    for name in names:
        assert first.scores[name].model_dump(exclude={"act_ms_max"}) == repeated.scores[name].model_dump(
            exclude={"act_ms_max"}
        ), f"Model state leaked between games: {name}"
    print("PASS all eight checkpoints load, act, retain identity and reset reproducibly", flush=True)

    stationary = {}
    for name in names:
        player = Still()
        player.name = name
        stationary[name] = player
    games = []
    for rotation, order in enumerate(orders):
        arena = BattleArena([stationary[name] for name in order], seed=args.seed - 1, max_steps=1)
        arena.state.cells.pos[:] = [(10 + 25 * (i % 4), 10 + 40 * (i // 4)) for i in range(8)]
        arena.state.cells.size[:] = [100 + 10 * ((names.index(name) + rotation) % 8) for name in order]
        arena.state.objects.pos[:] = (50, 90)
        game = record_game(arena, args.seed - 1, rotation)
        assert game.status.startswith("TIME UP")
        for name in names:
            expected_rank = 8 - ((names.index(name) + rotation) % 8)
            assert game.scores[name].rank == expected_rank, (name, game.scores[name].rank, expected_rank)
            assert game.scores[name].win == 0, "A timeout rank-one finish was incorrectly counted as a victory"
        games.append(game)
    timeouts = summarize(games)
    assert timeouts.games == 8 and timeouts.timeouts == 8
    for row in timeouts.standings.values():
        assert row.mean_rank == 4.5
        assert row.wins == 0 and row.timeout_firsts == 1
        assert row.survival_rate == 1.0 and row.mean_final_size == 135.0
    print("PASS identity survives seat rotations; timeout ranks and aggregate means are correct", flush=True)

    last_survivor = names[2]
    arena = BattleArena([stationary[name] for name in names], seed=args.seed - 2, max_steps=1)
    arena.state.cells.alive[:] = False
    arena.state.cells.alive[2] = True
    arena.state.objects.pos[:] = (50, 90)
    arena.state.cells.pos[2] = (10, 10)
    game = record_game(arena, args.seed - 2, 0)
    assert game.status == f"LAST SURVIVOR {last_survivor}"
    assert game.scores[last_survivor].win == 1 and sum(row.win for row in game.scores.values()) == 1
    games.append(game)

    size_winner = names[4]
    arena = BattleArena([stationary[name] for name in names], seed=args.seed - 3, max_steps=1)
    arena.state.cells.pos[:] = [(10 + 25 * (i % 4), 10 + 40 * (i // 4)) for i in range(8)]
    arena.state.cells.size[4] = 3999
    arena.state.objects.pos[:] = (50, 90)
    arena.state.objects.pos[0] = arena.state.cells.pos[4]
    arena.state.objects.size[0] = 4
    game = record_game(arena, args.seed - 3, 0)
    assert game.status == f"WINNER {size_winner}"
    assert game.scores[size_winner].win == 1 and sum(row.win for row in game.scores.values()) == 1
    games.append(game)

    summary = summarize(games)
    assert summary.games == 10 and summary.timeouts == 8
    assert summary.world_seeds == (args.seed - 3, args.seed - 2, args.seed - 1)
    for name, row in summary.standings.items():
        assert row.wins == int(name in (last_survivor, size_winner))
        assert row.survival_rate == (1.0 if name == last_survivor else 0.9)
        assert row.seed_ranks[args.seed - 1] == 4.5
    print("PASS actual victories, survival and world-seed grouping", flush=True)
    print("CANDIDATE_LEAGUE_CHECKS_PASSED", flush=True)


if __name__ == "__main__":
    main()
