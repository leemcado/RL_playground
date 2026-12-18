"""Exercise real training engines on death, victory, timeout and reset fixtures."""

from __future__ import annotations

import argparse
from dataclasses import fields
from typing import Literal, assert_never

import numpy as np

from cell_arena import ActionSpec, Config, Observation, ObsSpec, make_env
from cell_arena.agent import Agent
from cell_arena.core.api import StepOutput
from cell_arena.core.config import ArenaConfig
from cell_arena.core.state import WorldState
from cell_arena.engine.numpy_engine import NumpyArenaEngine
from cell_arena.train.numpy_env import NumpyTrainEnv


class Still(Agent):
    """Keep the learner stationary so fixtures determine the physical events."""

    action_spec = ActionSpec(mode="continuous")

    def act(self, obs: Observation) -> np.ndarray:
        return np.zeros((obs.batch_size, 3), dtype=np.float32)


def fixtures() -> list[WorldState]:
    """Build actual worlds; no engine result or termination flag is mocked."""
    worlds = [NumpyArenaEngine(ArenaConfig(), 3, seed=i).state for i in range(9)]
    for world in worlds:
        world.cells.pos[:] = [(10, 10), (40, 10), (70, 10)]
        world.cells.size[:] = 100
        world.cells.vel[:] = 0
        world.objects.pos[:] = (50, 60)
    for index in (1, 7):
        worlds[index].cells.pos[1] = (10, 10)
        worlds[index].cells.size[1] = 200
    for index in (2, 3):
        worlds[index].cells.pos[1] = (10, 10)
        worlds[index].cells.size[0] = 200
    worlds[3].cells.alive[2] = False
    for index, winner in ((4, 1), (5, 0)):
        worlds[index].cells.size[winner] = 3999
        worlds[index].objects.pos[0] = worlds[index].cells.pos[winner]
        worlds[index].objects.size[0] = 4
    crushed = worlds[8]
    crushed.cells.size[:2] = (600, 700)
    crushed.cells.alive[2] = False
    crushed.objects.pos[300:303] = (10, 10)
    crushed.objects.pos[303:306] = (40, 10)
    return worlds


def exercise(respawn: bool | None, backend: Literal["numpy", "jax"], mode: Literal["state", "image"]) -> StepOutput:
    """Verify independent outcomes through make_env and the actual step API."""
    learner = Still()
    learner.obs_spec = ObsSpec(mode=mode, resolution=16)
    config = Config({"opponents": ["bronze", "bronze"], "num_envs": 9, "max_steps": 10, "seed": 173})
    if respawn is not None:
        config = Config(config.to_dict() | {"respawn": respawn})
    env = make_env(config, learner, backend=backend, verbose=False)
    env.reset()
    worlds = fixtures()
    times = np.array([0, 0, 0, 0, 0, 0, 9, 9, 9])
    match backend:
        case "numpy":
            assert isinstance(env, NumpyTrainEnv)
            for engine, world in zip(env._engines, worlds, strict=True):
                engine._state = world
            env._t[:] = times
        case "jax":
            import jax
            import jax.numpy as jnp

            from cell_arena.engine.jax_engine import from_numpy_state
            from cell_arena.train.jax_env import JaxTrainEnv

            assert isinstance(env, JaxTrainEnv)
            assert env._state is not None
            batch = jax.tree.map(lambda *values: jnp.stack(values), *map(from_numpy_state, worlds))
            env._state = env._state._replace(world=batch, t=jnp.asarray(times))
            observations = jax.device_get(jax.vmap(env._observe_all)(batch))
            env._opp_obs = [Observation(**row) for row in observations[1:]]
        case unreachable:
            assert_never(unreachable)
    actions = np.zeros((9, 3), dtype=np.float32)
    out = env.step(actions)
    elimination = respawn is False
    expected_term = [False, elimination, False, elimination, True, True, False, elimination, elimination]
    expected_cut = [False] * 6 + [True, not elimination, not elimination]
    np.testing.assert_array_equal(out.terminated, expected_term, err_msg=f"{backend}: termination, respawn={respawn}")
    np.testing.assert_array_equal(out.truncated, expected_cut)
    np.testing.assert_array_equal(out.events.died, [False, True, False, False, False, False, False, True, True])
    np.testing.assert_array_equal(out.events.won, [False] * 5 + [True] + [False] * 3)
    np.testing.assert_allclose(out.events.size_after[[2, 3, 5, 8]], [300, 300, 4001, -150])
    np.testing.assert_array_equal(out.events.t, times + 1)
    np.testing.assert_allclose(out.obs.self_state[out.terminated | out.truncated, 0], 100)
    for observation in (out.obs, out.final_obs):
        assert np.isfinite(observation.self_state).all()
        if observation.image is not None:
            assert np.isfinite(observation.image).all()
        if observation.objects is not None:
            assert np.isfinite(observation.objects).all()
    if elimination:
        np.testing.assert_allclose(out.final_obs.self_state[[1, 3, 8], 0], [100, 300, 600])
        np.testing.assert_allclose(out.final_obs.self_state[1, 1:3], [10, 10])
    env.step(actions)
    match backend:
        case "numpy":
            assert isinstance(env, NumpyTrainEnv)
            alive = env._engines[2].state.cells.alive
        case "jax":
            assert isinstance(env, JaxTrainEnv)
            assert env._state is not None
            alive = np.asarray(env._state.world.cells.alive[2])
        case unreachable:
            assert_never(unreachable)
    np.testing.assert_array_equal(alive, [True, not elimination, True])
    print(f"PASS {backend} {mode} respawn={respawn}: physical events, termination, final_obs, autoreset, persistent death")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--numpy-only", action="store_true")
    parser.add_argument("--elimination-only", action="store_true")
    args = parser.parse_args()
    backends: tuple[Literal["numpy", "jax"], ...] = ("numpy",) if args.numpy_only else ("numpy", "jax")
    for backend in backends:
        for mode in ("state", "image"):
            if not args.elimination_only:
                default = exercise(None, backend, mode)
                explicit = exercise(True, backend, mode)
                for name in ("obs", "final_obs", "events"):
                    before, after = getattr(default, name), getattr(explicit, name)
                    for field in fields(before):
                        a, b = getattr(before, field.name), getattr(after, field.name)
                        if a is not None:
                            np.testing.assert_array_equal(a, b)
                print(f"PASS {backend} {mode}: omitted mode equals explicit respawn")
            exercise(False, backend, mode)
    print("TRAINING_MODE_CHECKS_PASSED")


if __name__ == "__main__":
    main()
