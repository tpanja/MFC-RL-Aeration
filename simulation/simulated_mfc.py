"""A simplified, simulated microbial fuel cell for trying the agent without hardware.

This is a teaching model, not a calibrated one. The constants below are
plausible round numbers, not values fitted to the physical cell, so results
from it say nothing about how the real system performs.

How it works, one step per simulated minute:
  * Oxygen at the cathode rises toward saturation while the pump is on and is
    used up while it is off.
  * Voltage follows oxygen with a delay. More oxygen helps, with diminishing
    returns. Too much hurts, because oxygen leaks to the anode bacteria.
  * Temperature, humidity and pH drift slowly. Temperature and pH affect output.
"""
import numpy as np
from gym import Env
from gym.spaces import Box, Discrete


class SimulatedCell:
    O2_SATURATION = 8.0     # mg/L
    AERATION_RATE = 0.15    # per minute, pump on
    O2_USE_RATE = 0.05      # per minute
    HALF_SATURATION = 1.0   # mg/L of oxygen giving half of the maximum effect
    INHIBITION = 12.0       # mg/L scale of the penalty for over-aeration
    MAX_VOLTAGE = 0.8       # volts
    RESPONSE_RATE = 0.2     # per minute, how fast voltage follows oxygen
    SENSOR_NOISE = 0.002    # volts

    def __init__(self, seed=None):
        self.rng = np.random.default_rng(seed)
        self.minute = 0
        self.oxygen = 2.0
        self.temperature = 25.0
        self.humidity = 50.0
        self.ph = 7.0
        self.voltage = self._target_voltage()

    def _target_voltage(self):
        o2 = self.oxygen
        oxygen_effect = o2 / (self.HALF_SATURATION + o2 + o2 ** 2 / self.INHIBITION)
        temperature_effect = np.exp(-((self.temperature - 30.0) / 15.0) ** 2)
        ph_effect = np.exp(-((self.ph - 7.0) / 1.5) ** 2)
        return self.MAX_VOLTAGE * oxygen_effect * temperature_effect * ph_effect

    def advance(self, pump_on):
        """Run the cell for one minute with the pump on or off."""
        self.minute += 1
        gain = self.AERATION_RATE * (self.O2_SATURATION - self.oxygen) if pump_on else 0.0
        self.oxygen = max(0.0, self.oxygen + gain - self.O2_USE_RATE * self.oxygen)

        day = 2 * np.pi * self.minute / (24 * 60)
        self.temperature += 0.05 * (25 + 2 * np.sin(day) - self.temperature) + self.rng.normal(0, 0.02)
        self.humidity += 0.05 * (50 - 5 * np.sin(day) - self.humidity) + self.rng.normal(0, 0.1)
        self.ph += 0.01 * (7.0 - self.ph) + self.rng.normal(0, 0.005)

        self.voltage += self.RESPONSE_RATE * (self._target_voltage() - self.voltage)

    def read(self):
        """Sensor readings: voltage, temperature, humidity, pH."""
        voltage = max(0.0, self.voltage + self.rng.normal(0, self.SENSOR_NOISE))
        return np.array([voltage, self.temperature, self.humidity, self.ph], dtype=np.float32)


class SimulatedMFCEnv(Env):
    """Same states, actions, reward and episode length as MFCEnv in the notebook.

    Each step is one simulated minute and returns immediately. As with the real
    cell, reset() starts a new episode but does not restore the cell itself.
    Uses the older Gym step/reset return format, which keras-rl2 expects.
    """

    EPISODE_STEPS = 5

    def __init__(self, seed=None):
        self.action_space = Discrete(2)  # 0 = pump off, 1 = pump on
        self.observation_space = Box(low=0.0, high=100.0, shape=(4,), dtype=np.float32)
        self.cell = SimulatedCell(seed)
        self.state = self.cell.read()
        self.steps_left = self.EPISODE_STEPS
        self.history = []  # (true voltage, pump on) for every simulated minute

    def step(self, action):
        last_voltage = self.state[0]
        self.cell.advance(bool(action))
        self.history.append((self.cell.voltage, int(action)))
        self.state = self.cell.read()
        reward = 1 if self.state[0] > last_voltage else -1
        self.steps_left -= 1
        return self.state, reward, self.steps_left == 0, {}

    def reset(self, **kwargs):
        self.steps_left = self.EPISODE_STEPS
        self.state = self.cell.read()
        return self.state

    def render(self):
        pass
