"""Train the project's DQN agent on the simulated cell and compare it with simple schedules.

    python simulation/run_simulation.py
    python simulation/run_simulation.py --seeds 5 --plot results.png
"""
import argparse
import os
import random

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import numpy as np
import tensorflow as tf
from rl.agents import DQNAgent
from rl.memory import SequentialMemory
from rl.policy import BoltzmannQPolicy
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam

from simulated_mfc import SimulatedMFCEnv

# keras-rl2 needs this to train an LSTM on TensorFlow 2.10.
tf.compat.v1.experimental.output_all_intermediates(True)

SCHEDULES = {
    "Pump always off": lambda minute: 0,
    "Pump always on": lambda minute: 1,
    "Fixed: 30 min on, 30 off": lambda minute: int(minute % 60 < 30),
    "Fixed: 5 min on, 15 off": lambda minute: int(minute % 20 < 5),
}


def build_agent():
    """The same network and settings as external_computer/full_rl_model.ipynb."""
    model = Sequential([
        LSTM(24, activation="relu", input_shape=(1, 4)),
        Dense(24, activation="relu"),
        Dense(24, activation="relu"),
        Dense(2, activation="linear"),
    ])
    agent = DQNAgent(model=model, memory=SequentialMemory(limit=50000, window_length=1),
                     policy=BoltzmannQPolicy(), nb_actions=2, nb_steps_warmup=9,
                     target_model_update=1e-2)
    agent.compile(Adam(learning_rate=1e-3), metrics=["mae"])
    return agent


def run_schedule(schedule, steps, seed):
    env = SimulatedMFCEnv(seed)
    for minute in range(steps):
        env.step(schedule(minute))
    return np.array(env.history)


def run_random(steps, seed):
    env = SimulatedMFCEnv(seed)
    for action in np.random.default_rng(seed).integers(0, 2, steps):
        env.step(action)
    return np.array(env.history)


def run_agent(train_steps, test_steps, seed):
    """Train on one simulated cell, then test without exploration on a fresh one.

    Returns the history from training and the history from testing.
    """
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.backend.clear_session()
    tf.random.set_seed(seed)
    agent = build_agent()
    train_env = SimulatedMFCEnv(seed + 1000)
    agent.fit(train_env, nb_steps=train_steps, visualize=False, verbose=0)
    env = SimulatedMFCEnv(seed)
    episodes = -(-test_steps // env.EPISODE_STEPS)
    agent.test(env, nb_episodes=episodes, visualize=False, verbose=0)
    return np.array(train_env.history), np.array(env.history[:test_steps])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train-steps", type=int, default=540, help="simulated minutes of training (default 540)")
    parser.add_argument("--test-steps", type=int, default=540, help="simulated minutes of testing (default 540)")
    parser.add_argument("--seeds", type=int, default=3, help="number of independent runs (default 3)")
    parser.add_argument("--plot", metavar="FILE", help="save a chart of the first run")
    args = parser.parse_args()

    runs = {name: [run_schedule(s, args.test_steps, seed) for seed in range(args.seeds)]
            for name, s in SCHEDULES.items()}
    runs["Random switching"] = [run_random(args.test_steps, seed) for seed in range(args.seeds)]
    runs["DQN, while training"] = []
    runs["DQN, after training"] = []
    for seed in range(args.seeds):
        print(f"Training agent, run {seed + 1} of {args.seeds}...", flush=True)
        training, testing = run_agent(args.train_steps, args.test_steps, seed)
        runs["DQN, while training"].append(training)
        runs["DQN, after training"].append(testing)

    print("\nSimulated cell only. These are not results from the physical fuel cell.\n")
    print(f"{'Controller':<26}{'Mean voltage (V)':>18}{'Pump on':>10}")
    for name, histories in runs.items():
        volts = [h[:, 0].mean() for h in histories]
        pump = np.mean([h[:, 1].mean() for h in histories])
        print(f"{name:<26}{np.mean(volts):>10.3f} ± {np.std(volts):.3f}{pump:>10.0%}")
    print("\nDQN after training, each run: " + ", ".join(
        f"{h[:, 0].mean():.3f} V at {h[:, 1].mean():.0%} pump time" for h in runs["DQN, after training"]))

    if args.plot:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(9, 4))
        for name, histories in runs.items():
            ax.plot(histories[0][:, 0], label=name)
        ax.set(xlabel="Simulated minutes", ylabel="Voltage (V)", title="Simulated cell, first run")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(args.plot, dpi=150)
        print(f"Saved {args.plot}")


if __name__ == "__main__":
    main()
