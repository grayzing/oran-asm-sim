# oran_asm_sim: an O-RU sleep-mode simulator for Gymnasium and RLlib

`oran_asm_sim` is a vectorised (numpy) downlink system-level simulator for studying **O-RU sleep control with the 3GPP Advanced Sleep Modes (SM1 to SM3)**. Each site hosts one O-RU, and each O-RU controls the power states of its three sectors. A controller chooses a sleep command for every sector once per decision step. The simulator returns the energy used and the QoS cost (delay, outage, dropped traffic) of that choice.

You can use it at three levels:

1. **As a plain simulator.** Call `ORANSystemSimulator.step(commands)` and read the metrics. RL libraries are not needed.
2. **As a Gymnasium environment.** `ORanASMEnv` has one central agent with a `MultiDiscrete` action (one entry per controllable sector).
3. **As an RLlib `MultiAgentEnv`.** `ORanASMMultiAgentEnv` has one agent per controllable O-RU. Each agent sets the sleep commands of its three sectors with a `MultiDiscrete([4, 4, 4])` action.

The default scenario is a two-tier **HetNet** over Downtown Los Angeles (see [HetNet topology](docs/Simulation-Model.md#hetnet-topology)):

| Tier | Where | Carrier | Numerology | Bandwidth | TX power (per sector) | Controlled by RL |
|---|---|---|---|---|---|---|
| Macro O-RUs (umbrella) | 1 tri-sector site per 6 mmWave sites, spread evenly over the area (8 by default) | 6 GHz | μ = 1 (30 kHz, 106 PRB) | 40 MHz | 49 dBm | no, always on |
| mmWave O-RUs | rooftop sites around it (viewshed placement) | 35 GHz | μ = 3 (120 kHz, 66 PRB) | 100 MHz | 35 dBm | yes |

LOS comes from building geometry. Everything (area, buildings, layout, tiers, radio, traffic, mobility, power model) is configurable; `{"hetnet": {"enabled": False}}` gives the original homogeneous 3.5 GHz network.

Full documentation is in the **[wiki](docs/Home.md)**.

---

## Installation

The package needs Python 3.9 or newer. The core simulator depends only on numpy and scipy. Install the extras you need:

```bash
pip install -e .                 # simulator only (numpy, scipy)
pip install -e ".[gym]"          # + Gymnasium environments
pip install -e ".[rllib]"        # + Ray RLlib and torch for training
pip install -e ".[viz,dev]"      # + matplotlib for plots, pytest for tests
```

Check the install:

```bash
pytest -q tests
```

To use real OpenStreetMap buildings instead of the synthetic city, see [Getting started](docs/Getting-Started.md).

## Quick start

```python
from oran_asm_sim import ORanASMEnv

env = ORanASMEnv({"env": {"seed": 0, "start_hour": 12.0}})
obs, info = env.reset()
for _ in range(10):
    action = env.action_space.sample()   # one sleep command (0..3) per sector
    obs, reward, terminated, truncated, info = env.step(action)
print(info["power_total_w"], info["qos_violation_frac"])
```

The first construction of a scenario builds the building raster, site placement and viewsheds. This takes about 10 s, and the results are cached on disk, so later runs start in well under a second.

Ready-made scripts:

```bash
python examples/run_baselines.py --out results                         # 24 h study of the non-learning baselines
python examples/train_rllib.py --mode single --preset fast --iters 50  # PPO, one central agent
python examples/train_rllib.py --mode multi --preset dtla_19site       # PPO, one agent per O-RU
python examples/plot_geometry.py --out results                         # buildings, viewsheds, placement
python -m oran_asm_sim.gui --preset fast                               # interactive browser visualiser
```


## Visualiser

`python -m oran_asm_sim.gui` opens an interactive map of a scenario in your browser: building raster and footprints, viewsheds, UE-to-sector associations, per-sector load and cell states, network KPIs, and manual or policy-driven stepping. See [Visualiser (GUI)](docs/Visualiser-GUI.md).

## Documentation

| Page | Contents |
|---|---|
| [Getting started](docs/Getting-Started.md) | installation, building data, first episode |
| [Simulation model](docs/Simulation-Model.md) | step structure, sleep commands, HetNet, channel, scheduler, power model |
| [Environments and agents](docs/Environments-and-Agents.md) | Gymnasium / RLlib envs, custom observation and reward, training |
| [Configuration](docs/Configuration.md) | config sections, presets and speed, own study area and buildings |
| [Visualiser (GUI)](docs/Visualiser-GUI.md) | browser visualiser |
| [Policies and evaluation](docs/Policies-and-Evaluation.md) | writing and evaluating policies, baseline results |
| [Graph VDN](docs/Graph-VDN.md) | observation sharing, GNN-VDN training, ablations |
| [RAN slicing](docs/RAN-Slicing.md) | eMBB / URLLC / mMTC slices |
| [Metrics reference](docs/Metrics-Reference.md) | `info` and `sim.last` keys |
| [Assumptions and limitations](docs/Assumptions-and-Limitations.md) | read before publishing results |

## Repository layout

```
oran_asm_sim/
  config.py        configuration dataclasses, PRESETS, preset()
  simulator.py     ORANSystemSimulator: the simulation engine (no RL dependencies)
  env.py           ORanASMEnv (single agent) and ORanASMMultiAgentEnv (one agent per O-RU, 3 sectors each)
  graph_env.py     ORanASMGraphEnv: UE-set observations shared with neighbouring O-RUs (with latency)
  vdn/             VDN / IQL with a recurrent Q-network (DRQN), incl. the DeepSet + GNN variant
  baselines.py     AlwaysOn, FixedASM (all SMk), LoadThresholdSleep, run_policy
  geometry.py      study area, building import and rasterisation, deployment
  placement.py     viewsheds and iterative max-visibility site placement
  channel.py       path loss, shadowing, penetration, MIMO link abstraction
  scheduler.py     proportional-fair scheduler
  slicing.py       RAN slicing: PRB partition, URLLC packet FIFO / latency, sliced busy energy
  traffic.py       per-slice traffic: FTP-3 (eMBB) with diurnal profile, URLLC / mMTC packets
  mobility.py      time-variant community mobility
  power.py         O-RU power model and ASM timing
  viz.py           plot_network() for maps
  gui/             browser visualiser: stdlib HTTP server + single-page canvas UI (python -m oran_asm_sim.gui)
examples/          baseline study, PPO / VDN / graph-VDN training, geometry and architecture figures
tools/             OSM building downloader, checkpoint converter (old 5-command -> ACTIVE/SM1..SM3)
tests/             pytest suite
docs/              wiki pages
results/           baseline outputs and figures
```
