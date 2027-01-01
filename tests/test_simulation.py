import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "simulation"))
from simulated_mfc import SimulatedCell, SimulatedMFCEnv  # noqa: E402


def run(actions, seed=0):
    env = SimulatedMFCEnv(seed)
    for action in actions:
        env.step(action)
    return env


def test_same_seed_gives_same_run():
    actions = [1, 0, 0, 1] * 20
    assert run(actions, 3).history == run(actions, 3).history


def test_readings_stay_in_the_observation_space():
    env = SimulatedMFCEnv(0)
    for action in np.random.default_rng(0).integers(0, 2, 2000):
        state, reward, _, _ = env.step(action)
        assert env.observation_space.contains(state)
        assert reward in (-1, 1)


def test_aeration_raises_oxygen_and_lack_of_it_starves_the_cell():
    on, off = SimulatedCell(0), SimulatedCell(0)
    for _ in range(120):
        on.advance(True)
        off.advance(False)
    assert on.oxygen > 2.0 > off.oxygen
    assert on.voltage > off.voltage


def test_reward_follows_measured_voltage():
    env = SimulatedMFCEnv(0)
    for action in [1, 0] * 50:
        before = env.state[0]
        state, reward, _, _ = env.step(action)
        assert reward == (1 if state[0] > before else -1)


def test_reset_starts_an_episode_but_keeps_the_cell():
    env = SimulatedMFCEnv(0)
    dones = [env.step(0)[2] for _ in range(5)]
    assert dones == [False] * 4 + [True]
    oxygen = env.cell.oxygen
    env.reset()
    assert env.cell.oxygen == oxygen
    assert env.step(0)[2] is False
