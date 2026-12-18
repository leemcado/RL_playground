"""Evaluate frozen candidates with balanced seats and resumable game records."""

from __future__ import annotations

import argparse
import hashlib
import platform
from pathlib import Path
from typing import Final, Self

import battle
import numpy as np
import pydantic
import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator

import cell_arena
from cell_arena.agent import Agent
from cell_arena.play import BattleArena, load_agent

POPULATION: Final = (
    ("incumbent", "ppo_agent_moonsu.py", "league_cont_v1_5.0M.pt"),
    ("elimination", "ppo_agent_moonsu.py", "elimination_s149.pt"),
    ("respawn", "ppo_agent_moonsu.py", "respawn_s149.pt"),
    ("duel1", "ppo_agent_moonsu.py", "duel1_s79.pt"),
    ("duel7", "ppo_agent_moonsu.py", "duel7_s79.pt"),
    ("discrete", "ppo_discrete_moonsu.py", "discrete_d5_anneal_12.0M.pt"),
    ("state", "ppo_state_moonsu.py", "st_d5_poolfix_15.0M.pt"),
    ("anneal", "ppo_agent_moonsu.py", "d5_anneal_12.0M.pt"),
)


class PopulationMember(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    id: str = Field(min_length=1)
    source: Path
    weights: Path


class Population(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    members: tuple[PopulationMember, ...] = Field(min_length=8, max_length=8)

    @model_validator(mode="after")
    def unique_ids(self) -> Self:
        if len({member.id for member in self.members}) != len(self.members):
            raise ValueError("Population IDs must be unique")
        return self


class Candidate(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    id: str
    source: Path
    weights: Path
    source_sha256: str
    weights_sha256: str


class Manifest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    candidates: tuple[Candidate, ...]
    seed_start: int = Field(ge=0)
    seed_count: int = Field(ge=1)
    max_steps: int = Field(ge=1)
    runner_sha256: str
    battle_sha256: str
    framework_sha256: str
    versions: dict[str, str]


class Score(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    rank: int = Field(ge=1, le=8)
    win: int = Field(ge=0, le=1)
    avg_size: float
    final_size: float
    deaths: int = Field(ge=0, le=1)
    act_ms_max: float
    alive: bool


class GameRecord(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    seed: int
    rotation: int
    seats: tuple[str, ...]
    steps: int
    status: str
    scores: dict[str, Score]


class Standing(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    mean_rank: float
    wins: int
    survival_rate: float
    mean_size: float
    mean_final_size: float
    timeout_firsts: int
    seed_ranks: dict[int, float]


class Summary(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    games: int
    world_seeds: tuple[int, ...]
    timeouts: int
    standings: dict[str, Standing]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_candidates(root: Path, population_path: Path | None = None) -> tuple[Candidate, ...]:
    """Fingerprint the source and weights before loading frozen players."""
    population = (
        Population.model_validate_json(population_path.read_text(encoding="utf-8"))
        if population_path is not None
        else Population(members=tuple(PopulationMember(id=name, source=Path(source), weights=Path(weights))
                                      for name, source, weights in POPULATION))
    )
    return tuple(
        Candidate(id=member.id, source=root / member.source, weights=root / member.weights,
                  source_sha256=sha256(root / member.source), weights_sha256=sha256(root / member.weights))
        for member in population.members
    )


def load_players(candidates: tuple[Candidate, ...]) -> dict[str, Agent]:
    """Use unique instance names so shared agent classes cannot merge scores."""
    players = {}
    for candidate in candidates:
        player = load_agent(f"{candidate.source}@{candidate.weights}", device="cpu")
        player.name = candidate.id
        players[candidate.id] = player
    return players


def seat_order(candidates: tuple[Candidate, ...], seed: int, rotation: int) -> tuple[str, ...]:
    """Every candidate occupies every seat once across a seed's rotations."""
    permutation = np.random.default_rng(seed).permutation(len(candidates))
    return tuple(candidates[permutation[(i + rotation) % len(candidates)]].id for i in range(len(candidates)))


def record_game(arena: BattleArena, seed: int, rotation: int) -> GameRecord:
    """Collect results through the same evaluator used for previous comparisons."""
    rows = battle.play_headless(arena)
    alive = dict(zip(arena.names, map(bool, arena.state.cells.alive), strict=True))
    return GameRecord(
        seed=seed, rotation=rotation, seats=tuple(arena.names), steps=arena.t, status=arena.status,
        scores={name: Score.model_validate(row | {"alive": alive[name]}) for name, row in rows.items()},
    )


def summarize(games: list[GameRecord]) -> Summary:
    """Aggregate actual wins separately from timeout ranks, including seed blocks."""
    seeds = tuple(sorted({game.seed for game in games}))
    standings = {}
    for name in games[0].seats:
        rows = [game.scores[name] for game in games]
        standings[name] = Standing(
            mean_rank=float(np.mean([row.rank for row in rows])),
            wins=sum(row.win for row in rows),
            survival_rate=float(np.mean([row.alive for row in rows])),
            mean_size=float(np.mean([row.avg_size for row in rows])),
            mean_final_size=float(np.mean([row.final_size for row in rows])),
            timeout_firsts=sum(game.status.startswith("TIME UP") and game.scores[name].rank == 1 for game in games),
            seed_ranks={seed: float(np.mean([game.scores[name].rank for game in games if game.seed == seed]))
                        for seed in seeds},
        )
    ordered = sorted(standings, key=lambda name: (standings[name].mean_rank, -standings[name].wins,
                                                 -standings[name].survival_rate, name))
    return Summary(games=len(games), world_seeds=seeds,
                   timeouts=sum(game.status.startswith("TIME UP") for game in games),
                   standings={name: standings[name] for name in ordered})


def publish(path: Path, record: BaseModel) -> None:
    """Expose complete JSON only; an interrupted temporary file is never resumed."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(record.model_dump_json(indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=10000)
    parser.add_argument("--population", type=Path, help="JSON roster; defaults to the original eight candidates")
    args = parser.parse_args()
    torch.set_num_threads(1)
    framework = hashlib.sha256()
    package = Path(cell_arena.__file__).parent
    for source in sorted(package.rglob("*.py")):
        framework.update(str(source.relative_to(package)).encode() + b"\0" + source.read_bytes())
    manifest = Manifest(
        candidates=load_candidates(args.candidate_dir.resolve(), args.population),
        seed_start=args.seed, seed_count=args.seeds,
        max_steps=args.max_steps, runner_sha256=sha256(Path(__file__)), battle_sha256=sha256(Path(battle.__file__)),
        framework_sha256=framework.hexdigest(),
        versions={"python": platform.python_version(), "numpy": np.__version__, "torch": torch.__version__,
                  "pydantic": pydantic.__version__},
    )
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "manifest.json"
    if manifest_path.exists():
        if Manifest.model_validate_json(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise SystemExit("Cannot resume: candidate, code, version or schedule manifest changed.")
    else:
        publish(manifest_path, manifest)
    players = load_players(manifest.candidates)
    games = []
    for seed in range(manifest.seed_start, manifest.seed_start + manifest.seed_count):
        for rotation in range(len(manifest.candidates)):
            order = seat_order(manifest.candidates, seed, rotation)
            path = args.output / f"game_{seed}_{rotation}.json"
            if path.exists():
                game = GameRecord.model_validate_json(path.read_text(encoding="utf-8"))
                if game.seed != seed or game.rotation != rotation or game.seats != order or set(game.scores) != set(order):
                    raise SystemExit(f"Cannot resume: game identity mismatch in {path}")
            else:
                arena = BattleArena([players[name] for name in order], seed=seed,
                                    max_steps=manifest.max_steps, respawn=False)
                game = record_game(arena, seed, rotation)
                publish(path, game)
            games.append(game)
            print(f"GAME {seed} rotation={rotation} steps={game.steps} status={game.status}", flush=True)
    summary = summarize(games)
    publish(args.output / "summary.json", summary)
    for name, row in summary.standings.items():
        print(f"{name:12} rank={row.mean_rank:.4f} wins={row.wins} survival={row.survival_rate:.4f}")
    print(f"LEAGUE_DONE games={summary.games} world_seeds={len(summary.world_seeds)} timeouts={summary.timeouts}",
          flush=True)


if __name__ == "__main__":
    main()
