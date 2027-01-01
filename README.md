# AI-Controlled Aeration for Microbial Fuel Cells

**Deep reinforcement learning that decides when to aerate a wastewater-powered fuel cell, raising voltage while cutting aeration time.**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?logo=tensorflow&logoColor=white)
![Raspberry Pi](https://img.shields.io/badge/Raspberry%20Pi-A22846?logo=raspberrypi&logoColor=white)
![Firebase](https://img.shields.io/badge/Firebase-FFCA28?logo=firebase&logoColor=black)

## Results

| Metric | AI-controlled vs. standard aeration |
|---|---|
| Average voltage output | **+17%** |
| Time spent aerating | **−33%** |
| Statistical significance | Confirmed with an independent t-test |
| Mean episode reward of the RL agent | **+16.14** |

Data came from repeated trials on a physical two-chamber fuel cell over **four months**.

**Recognition:** U.S. Presidential AI Challenge, Michigan State Winner (2026); National STEM Champion (Environmental Stewardship); GENIUS Olympiad Gold Medal in Science & Energy (1 of 20 golds from 2,723 projects in 70+ countries); and the NASA Earth System Science Award (1st place, Science and Engineering Fair of Metro Detroit, 2023).

## The problem

Treating wastewater takes a lot of energy, and much of it goes to aeration (pumping in air). A microbial fuel cell (MFC) offers another way: bacteria break down the waste and produce electricity as they do it.

But an MFC still needs oxygen at its cathode, usually from an air pump, and most setups run that pump on a **fixed schedule**. The schedule can't respond to what's happening in the cell. Too little air limits the electricity it makes, and too much wastes energy on pumping.

## My solution

I replaced the fixed schedule with an AI controller. A Raspberry Pi reads the cell's voltage, temperature, humidity and pH. Every 60 seconds, a reinforcement learning agent uses those readings to turn the air pump on or off, and it learns from whether output rises or falls.

Over four months of trials on a physical two-chamber cell, it raised average voltage by **17%** and cut aeration time by **33%** compared with standard aeration.

## Beyond fuel cells

Aeration is a major energy cost across wastewater treatment, not just in microbial fuel cells. The same approach, using live sensor data to decide when to aerate, could be adapted to conventional systems such as activated sludge tanks. That would mean rewarding the agent for water quality and energy use instead of voltage, and testing it within safe operating limits. So far, I've tested it only on a microbial fuel cell.

## How it works

```mermaid
flowchart LR
    A[Two-chamber MFC] -->|voltage, temperature, humidity, pH| B[Raspberry Pi<br/>sensor hub]
    B -->|readings| F[(Firebase)]
    B <-->|TCP sockets| C[Control computer<br/>DQN agent]
    C -->|aerate on / off| B
    B -->|relay| D[Air pump]
    D --> A
```

1. **Sensing.** A Raspberry Pi reads the cell's voltage along with temperature, humidity and pH in real time and logs every reading to a Google Firebase database.
2. **Decision.** A control computer requests the latest readings over a TCP socket and passes them to the reinforcement learning agent.
3. **Action.** The agent chooses to switch the aerator on or off for the next 60 seconds. The command goes back to the Pi, which drives the air pump through a relay.
4. **Learning.** After each step the agent is rewarded when the cell's output rises and penalized when it falls, so over time it learns which conditions call for aeration.

### The reinforcement learning agent

| Component | Design |
|---|---|
| Environment | Custom OpenAI Gym environment (`MFCEnv`) wrapping the physical cell |
| State | 4 live sensor readings |
| Actions | Aerator off / aerator on, held for 60 seconds |
| Reward | +1 if output increased over the step, −1 otherwise |
| Algorithm | Deep Q-Network (DQN) from keras-rl |
| Q-network | LSTM (24 units) → Dense (24) → Dense (24) → 2 Q-values |
| Exploration | Boltzmann (softmax) policy |
| Training | Adam optimizer (learning rate 1e-3), soft target updates (τ = 0.01), 540 real-time steps (about 9 hours per run) |

Because every step happens on real hardware in real time, the agent was designed to learn from a small number of interactions instead of millions of simulated ones.

## Hardware

- Two-chamber microbial fuel cell built for this project
- Raspberry Pi as the IoT sensor hub and relay controller
- Voltage, temperature, humidity and pH sensors
- Relay-switched air pump for aeration

### Circuit diagram

![Circuit diagram](https://github.com/user-attachments/assets/6231cb57-40c1-41dc-ab30-5c61c2e49e9a)

### Prototype

![Prototype](https://github.com/user-attachments/assets/082fc6b8-9879-49fe-9895-d9b90a4da23b)

![Project at the Science and Engineering Fair of Metro Detroit, 2024](https://www.sefmd.org/archiveUploads/2024/2012/2012_06.jpg)

## Repository structure

```
external_computer/
├── full_rl_model.ipynb   # Gym environment, DQN agent, training loop
├── comm.py               # Socket commands: read sensors, switch aerator on/off
├── server.py             # Socket server used to test the link to the Pi
└── client.py             # Socket client used to test the link to the Pi
simulation/
├── simulated_mfc.py      # Simplified fuel cell with the same states, actions and reward
└── run_simulation.py     # Trains the agent and compares it with simple schedules
tests/
└── test_simulation.py    # Checks on the simulated cell
```

## Running it

The notebook controls a live fuel cell, so it needs the hardware on the same network. Use Python 3.10, because keras-rl2 does not work with newer TensorFlow versions.

```bash
pip install -r requirements.txt
jupyter notebook external_computer/full_rl_model.ipynb
```

Before running, set the Raspberry Pi and control computer IP addresses in `comm.py` to match your network.

## Try it without hardware

`simulation/` has a simplified fuel cell, so you can run the same agent on a laptop. With Python 3.10:

```bash
pip install -r requirements.txt
python simulation/run_simulation.py --seeds 8
python -m pytest
```

The simulated cell is a teaching model. Its constants are plausible round numbers, not values fitted to the physical cell, so **these results say nothing directly about the real system**. Averages over 8 runs of 540 simulated minutes:

| Controller | Mean voltage | Pump on |
|---|---|---|
| Fixed: 5 min on, 15 off | 0.473 V | 25% |
| DQN, while training | 0.468 V | 45% |
| Random switching | 0.467 V | 51% |
| Fixed: 30 min on, 30 off | 0.457 V | 50% |
| Pump always on | 0.452 V | 100% |
| DQN, after training | 0.086 V | 10% |
| Pump always off | 0.030 V | 0% |

In simulation the agent does not learn a useful policy. While training it does about as well as random switching, and once exploration is turned off it often leaves the pump off.

## Limitations

- **The reward may be too weak.** It gives +1 or −1 for whether voltage rose in the last minute, not for how high it is. That can favor short rises over steady output.
- **The inputs are not scaled.** Voltage is a much smaller number than temperature or humidity in the simulation, so the network may barely use it.
- **Training is short.** 540 steps is very little for a DQN.
- **A stronger comparison is needed.** The physical results above compare the agent with standard aeration. Comparing it with random switching and a tuned timer would show how much of the gain comes from learning and how much from aerating intermittently.

## Abstract

This study investigates the efficiency of microbial fuel cells in generating electricity from wastewater using a novel IoT-based, AI-driven aeration control system. Existing approaches control aeration poorly, which either wastes electricity on aeration or holds back generation. A low-cost Raspberry Pi IoT system was built to track temperature, humidity, pH and voltage in real time while harvesting renewable energy from a two-chamber MFC with relay-operated aeration. Data from multiple trials over four months were stored in Google Firebase. A reinforcement learning model with an LSTM network was developed to optimize aeration for electricity production. An independent t-test confirmed a significant difference between AI-driven and conventional aeration: AI-driven aeration increased average voltage by 17% and reduced aeration time by 33.33%, with an average agent reward of +16.14. Contrary to expectation, the AI-driven system was as stable as the conventional one, possibly because of microbial adaptation. The results show that intelligent, intermittent aeration is a promising, low-cost way to improve electricity generation in wastewater treatment.

## License

The code is released under the [MIT License](LICENSE).

## Author

**Tanay Panja** · [tpanja.github.io](https://tpanja.github.io) · [GitHub](https://github.com/tpanja)
