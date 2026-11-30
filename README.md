# oran_asm_sim: an O-RU sleep-mode simulator for Gymnasium and RLlib

`oran_asm_sim` is a vectorised (numpy) downlink system-level simulator for studying **O-RU sleep control with the 3GPP Advanced Sleep Modes (SM1 to SM3)**. Each site hosts one O-RU, and each O-RU controls the power states of its three sectors. A controller chooses a sleep command for every sector once per decision step. The simulator returns the energy used and the QoS cost (delay, outage, dropped traffic) of that choice.

You can use it at three levels:

1. **As a plain simulator.** Call `ORANSystemSimulator.step(commands)` and read the metrics. RL libraries are not needed.
2. **As a Gymnasium environment.** `ORanASMEnv` has one central agent with a `MultiDiscrete` action (one entry per controllable sector).
3. **As an RLlib `MultiAgentEnv`.** `ORanASMMultiAgentEnv` has one agent per controllable O-RU. Each agent sets the sleep commands of its three sectors with a `MultiDiscrete([4, 4, 4])` action.

The default scenario is a two-tier **HetNet** over Downtown Los Angeles (see [HetNet topology](#hetnet-topology)):

| Tier | Where | Carrier | Numerology | Bandwidth | TX power (per sector) | Controlled by RL |
|---|---|---|---|---|---|---|
| Macro O-RUs (umbrella) | 1 tri-sector site per 6 mmWave sites, spread evenly over the area (8 by default) | 6 GHz | μ = 1 (30 kHz, 106 PRB) | 40 MHz | 49 dBm | no, always on |
| mmWave O-RUs | rooftop sites around it (viewshed placement) | 35 GHz | μ = 3 (120 kHz, 66 PRB) | 100 MHz | 35 dBm | yes |

LOS comes from building geometry. Everything (area, buildings, layout, tiers, radio, traffic, mobility, power model) is configurable; `{"hetnet": {"enabled": False}}` gives the original homogeneous 3.5 GHz network.

---

## Contents

- [Installation](#installation)
- [Quick start](#quick-start)
- [How a step works](#how-a-step-works)
- [Environments and agents](#environments-and-agents)
- [Running your own experiments](#running-your-own-experiments)
  - [Configuring a scenario](#configuring-a-scenario)
  - [Using your own study area and buildings](#using-your-own-study-area-and-buildings)
  - [Visualising and stepping a scenario](#visualising-and-stepping-a-scenario)
  - [Writing and evaluating a policy](#writing-and-evaluating-a-policy)
  - [Using the simulator without Gymnasium](#using-the-simulator-without-gymnasium)
  - [Defining your own observation and reward](#defining-your-own-observation-and-reward)
  - [Training with RLlib](#training-with-rllib)
  - [Graph VDN with observation sharing](#graph-vdn-with-observation-sharing)
  - [RAN slicing](#ran-slicing)
  - [Metrics reference](#metrics-reference)
- [Model details](#model-details)
- [Presets and speed](#presets-and-speed)
- [Baseline results](#baseline-results)
- [Assumptions and limitations](#assumptions-and-limitations)
- [Repository layout](#repository-layout)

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

**Building data (optional but recommended).** If you do not provide building footprints, the simulator generates a clearly labelled *synthetic* DTLA-like city and prints a warning. To use real OpenStreetMap buildings, download them once:

```bash
python tools/fetch_osm_buildings.py --out data/dtla_buildings.geojson
```

and pass `{"geometry": {"buildings_geojson": "data/dtla_buildings.geojson"}}` in your config.

---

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

---

## How a step works

**Decision step.** One call to `step()` holds the sleep commands for `env.decision_interval_s` (default 1 s). The default is at the slow end of the Near-RT RIC control loop (10 ms to 1 s).

**Mini-periods.** Each step is split into `env.n_mini` scheduling mini-periods (default 10 × 100 ms). Each mini-period runs these stages in order:

1. Mobility: UEs move.
2. Large-scale channel and RSRP association, with 3 dB handover hysteresis.
3. FTP-3 traffic arrivals.
4. Load-coupled per-RBG interference.
5. 2x2 fast fading, and rank/CQI selection.
6. Proportional-fair scheduling, which drains the UE buffers.
7. Energy integration with the sleep-mode model.

A mini-period stands for `dt / slot × TDD-DL-fraction` slots that share one fading realisation.

**Actions.** Each sector takes one of four commands (SM4 is out of scope):

| Command | Meaning |
|---|---|
| 0 | **ACTIVE.** The sector is on air. Between bursts it idles at signalling load (SSB/PDCCH/CSI-RS, ≈ 7 % PRB-equivalent). |
| 1, 2, 3 | **SMk.** Put the sector to sleep in SMk (see below). |

When sector *i* is commanded into SMk:

1. take *L*, the set of UEs served by *i*;
2. hand off every *u* in *L* to the on-air sector *j* ≠ *i* with the best RSRP (the cell-selection metric, including the tier CRE offset; *j* may be a sibling sector on the same site or the macro). A UE with no on-air sector above `radio.rsrp_min_dbm` drops into outage;
3. place *i* into SMk.

The hand-off happens at the start of the decision step and is counted as a forced handover (`ho_forced`). The sector then takes the Table I deactivation time (35.5 µs / 0.5 ms / 5 ms) at transition power and sleeps at the SMk power for as long as the command holds. While asleep it is off air: it sends no SSB, takes no UEs and causes no interference. An ACTIVE command wakes it after the Table I activation time, during which UEs can attach but are not yet served. Commanding a different SMk' while asleep re-enters the new level, taking its deactivation time.

You can restrict the commands an agent may use with `env.action_set`, for example `(0, 3)`. Action indices then map to those commands in order.

**Old checkpoints.** VDN / GNN-VDN checkpoints trained with the earlier 5-command model (opportunistic SM1..SM3 plus SM4) can be converted to the current action and observation sizes:

```bash
python tools/convert_checkpoint.py results/gnn_vdn/gnn_vdn/checkpoint     # writes ..._sm123
```

The converter drops the SM4 Q-head entries and the `cmd4` observation columns, and keeps the Q-values of commands 0..3 exactly. It also rewrites the spaces and `obs_layout` stored in the checkpoint and slices the Adam state, so `Algorithm.from_checkpoint` can resume training. Commands 1..3 now mean something different, so treat a converted network as a warm start rather than a trained policy.

---

## Environments and agents

**O-RUs and sectors.** Each site hosts one O-RU, and each O-RU drives three sectors (azimuths 30°/150°/270°, rotated per site by viewshed placement). Every sector has its own RF chain and its own sleep state, so commands are given per sector. `sim.dep.sector_site[s]` gives the site (O-RU) of sector `s`.

**Always-on sectors.** The HetNet macro O-RUs are not agents. `sim.ctrl` lists the controllable (mmWave) sector indices and `sim.controllable` is the matching `[S]` mask. `sim.step(commands)` still takes one command per sector (all `S`), but commands for the macro sectors are ignored (always 0, ACTIVE). The macro's power counts towards `power_total_w`.

**Single agent (`ORanASMEnv`).** One central controller. The action is `MultiDiscrete([L] * len(env.ctrl))`, one command index per controllable sector, where `L = len(env.action_set)`. The per-sector observation covers the controllable sectors; the macro's mean utilisation and share of attached UEs are in the global features (`macro_util`, `macro_ue_frac`).

**Multi-agent (`ORanASMMultiAgentEnv`).** One agent per controllable O-RU, with IDs `"oru_0"`, `"oru_1"`, ... Agent `oru_i` sits on site `ma.oru_site[i]`, controls the three sectors `ma.sectors_of[i]`, in that order, and its action is `MultiDiscrete([L, L, L])`. All agents act at every step. To convert per-O-RU actions to a per-sector array over all `S` sectors, call `ma.sector_actions(actions)` with either a dict keyed by agent ID or an array of shape `[n_oru, 3]`; agents missing from a dict, and the macro sectors, get command index 0. The full metrics `info` dict is attached to the first agent's info.

| Attribute | Shape | Meaning |
|---|---|---|
| `ma.n_oru` | | number of controllable O-RUs (mmWave sites) |
| `ma.oru_site` | `[n_oru]` | site index of each agent |
| `ma.sectors_of` | `[n_oru, 3]` | sector indices controlled by each O-RU |
| `ma.core` | | the underlying `ORanASMEnv`; the simulator is `ma.core.sim` |

---

## Running your own experiments

### Configuring a scenario

All configuration lives in nested dataclasses in [oran_asm_sim/config.py](oran_asm_sim/config.py):

| Section | Class | Controls |
|---|---|---|
| `geometry` | `GeometryConfig` | study area, buildings, site layout and placement |
| `radio` | `RadioConfig` | carrier, bandwidth, antennas, path loss, link adaptation, handover |
| `mobility` | `MobilityConfig` | community mobility model, daily schedule, speeds |
| `traffic` | `TrafficConfig` | FTP-3 file size and rate, diurnal profile, delay budget |
| `power` | `PowerConfig` | O-RU power model and sleep-mode parameters |
| `env` | `EnvConfig` | step length, episode length, UE count, start hour, reward weights, seed |
| `hetnet` | `HetNetConfig`, `TierConfig` | macro / mmWave tiers: carrier, numerology, bandwidth, TX power, antenna, CRE offset, macro position |

Every default value has its source cited inline in `config.py`. Each environment takes a partial nested dict, which is the same format as RLlib's `env_config`. Any key you leave out keeps its default:

```python
env = ORanASMEnv({
    "radio": {"scenario": "UMi"},                      # UMi defaults (h_BS, ISD, ...) are applied for you
    "traffic": {"peak_rate_files_per_s": 2.0, "delay_budget_s": 0.2},
    "env": {"n_ues": 600, "episode_steps": 900, "random_start": True, "seed": 1},
})
```

Dotted keys also work: `{"radio.scenario": "UMi", "env.seed": 1, "hetnet.small.fc_ghz": 28.0}`. A misspelled key raises `KeyError`, so typos fail loudly.

**Presets.** The presets in `PRESETS` are named starting points:

```python
from oran_asm_sim.config import preset
cfg = preset("dtla_19site", env={"seed": 3, "episode_steps": 600})   # returns a SimConfig
env = ORanASMEnv(cfg)
```

See [Presets and speed](#presets-and-speed) for what each preset contains.

**Seeds and reproducibility.** Set `env.seed`. Each `reset()` without an explicit seed moves on to a new but deterministic seed. Under RLlib, each env runner gets its own offset automatically. Pass `env.reset(seed=..., options={"start_hour": h})` to pin an episode to an exact seed and time of day.

### Using your own study area and buildings

The study area is a WGS-84 bounding box, `geometry.bbox = (south, west, north, east)`. To simulate another city:

```bash
python tools/fetch_osm_buildings.py --bbox 40.700 -74.020 40.720 -73.990 --out data/fidi.geojson
```

```python
env = ORanASMEnv({"geometry": {
    "bbox": (40.700, -74.020, 40.720, -73.990),
    "buildings_geojson": "data/fidi.geojson",
}})
```

The simulator accepts building footprints as GeoJSON or raw Overpass/OSM JSON. Heights come from `height`, `HEIGHT`, `building:height` or `building:levels × 3.5 m`. For other sources, set `building_height_field` and `building_height_scale`; for example, the LA County building outlines use `building_height_field="HEIGHT", building_height_scale=0.3048`.

**Site layout** (`geometry.layout`):

- `"viewshed"` (default): iterative maximum-visibility rooftop placement (Masrur et al., arXiv:2511.22105, Sec. III-A). The main knobs are `max_sites`, `min_gain_frac`, `coverage_target`, `cand_min_height_m` / `cand_max_height_m`, `candidate_spacing_m`, `max_candidates`, `viewshed_radius_m`, `mast_height_m`, `optimize_azimuth` and `tilt_ground_m`.
- `"fill"`: a hexagonal lattice tiling the bbox, with spacing `isd_m`.
- `"rings"`: the classic 19-site / 57-cell cluster (`n_rings=2`) centred on the bbox.

All three layouts use LOS computed from the buildings. Set `radio.los_model="stochastic"` to use the TR 38.901 LOS probability instead.

The paper's placement rule is "add sites until visibility stops improving". Over a 3.7 × 2.9 km downtown this would add hundreds of sites, because the gain per site decays slowly (2.4 % for the first site and still 0.5 % at site 60). The defaults therefore stop at 45 sites, roughly the density of a 500 m ISD grid. Set `min_gain_frac=0` and raise `max_sites` to apply the strict rule. Visibility-driven placement is a mmWave heuristic: at 3.5 GHz, NLOS links carry most of the traffic, so the LOS-coverage figure is a siting criterion, not a coverage KPI.

**Caches.** Rasters, placements and viewsheds are cached in `~/.cache/oran_asm_sim`. Set `$ORAN_ASM_CACHE` or `geometry.cache_dir` to use another location. Cache entries are keyed by a content hash of the geometry and placement parameters, so changing any of them triggers a recompute and stale results are never used.

### Visualising and stepping a scenario

`python -m oran_asm_sim.gui` opens an interactive map of a scenario in your browser. It is for checking the imported geometry, the viewsheds and the UE-to-sector associations, and for stepping the simulation by hand. It needs only the standard library: a local HTTP server on `127.0.0.1:8765` and a single page in `oran_asm_sim/gui/static/index.html`.

```bash
python -m oran_asm_sim.gui                                             # default DTLA scenario
python -m oran_asm_sim.gui --preset fast --hour 18 --warmup 5
python -m oran_asm_sim.gui --buildings data/ucr_buildings.geojson --fit-bbox
python -m oran_asm_sim.gui --buildings my.geojson --bbox 34.036 -118.270 34.062 -118.230
python -m oran_asm_sim.gui --config my_cfg.json --set env.n_ues=500 --set geometry.layout=fill
python -m oran_asm_sim.gui --policy my_pkg.my_mod:MyPolicy            # extra policy in the dropdown
```

`--fit-bbox` sets the study area to the extent of the building file. If the file does not overlap `geometry.bbox`, the visualiser prints both extents and stops.

What you can check:

| Layer / panel | What it shows |
|---|---|
| Building heights, source footprints | The 5 m height raster the simulator uses, with the original GeoJSON polygons drawn over it, so you can spot rasterisation and projection errors. |
| LOS coverage | Number of sites of each tier with LOS to each outdoor cell (red: no LOS to any site). |
| Selected viewshed | The cached viewshed of the clicked site. **Check viewshed vs ray-trace** compares it with `BuildingRaster.los_raytrace` on 3000 random cells and marks the cells where they disagree. |
| UE→site links, UE colour | Each UE's serving site. UEs can also be coloured by LOS/NLOS to the serving sector (indoor UEs take the LOS state of their facade cell), throughput, offered load, backlog or SINR. |
| Sector colour | Cell state (on, deactivating, SM1 to SM3, activating), command, utilisation, attached UEs, offered or served load, offered/served ratio, power or mean SINR. |
| Inspector (click a UE) | The best sectors by the cell-selection metric, with RSRP, CRE offset, LOS, distance and SINR, and why the UE is attached where it is (best metric, held by hysteresis, or outage). |
| Inspector (click a site) | Site and per-sector load, and ACTIVE/SM1/SM2/SM3 buttons that set the sector commands by hand. |
| KPIs, history, busiest sectors | Network KPIs for the last step, sparklines of power, throughput, QoS, outage and sleep fraction, and the 10 busiest sectors. |

Step with **Step**, **Step ×N** or **Play**, under any baseline policy, `random`, `manual` (the commands you set in the inspector) or a `--policy` callable `fn(env, obs) -> levels`. That callable has the same interface as `oran_asm_sim.baselines`; a class is instantiated first. Keys: <kbd>Space</kbd> steps, <kbd>Shift</kbd>+<kbd>Space</kbd> steps N, <kbd>P</kbd> plays, <kbd>F</kbd> fits the view, <kbd>0</kbd> to <kbd>3</kbd> command the selected sector(s), and <kbd>Esc</kbd> clears the selection.

### Writing and evaluating a policy

A policy is any callable `policy(env, obs) -> commands` that returns an integer array of length `env.S` with values in `0..3` (0 = ACTIVE, 1..3 = SM1..SM3). `run_policy` runs one episode and returns the per-step `info` dicts, with the reward included:

```python
import numpy as np
from oran_asm_sim import ORanASMEnv
from oran_asm_sim.baselines import AlwaysOn, FixedASM, LoadThresholdSleep, run_policy

class NightSM3:
    """Active by day; between 01:00 and 05:00, put sectors whose would-be UEs are few into SM3."""
    name = "night SM3"

    def __call__(self, env, obs=None):
        sim = env.sim
        hour = (sim.t / 3600) % 24
        cmd = np.zeros(env.S, int)
        if 1 <= hour < 5:
            pot = np.bincount(sim.best_sector_if_all_on(), minlength=sim.S)[env.ctrl]
            cmd[pot <= 3] = 3
        return cmd

env = ORanASMEnv({"env": {"seed": 0}})
for pol in [AlwaysOn(), FixedASM(2), LoadThresholdSleep(), NightSM3()]:
    rows = run_policy(env, pol, n_steps=60, seed=42, start_hour=3.0)
    print(f"{pol.name:24s} power={np.mean([r['power_total_w'] for r in rows]):8.0f} W  "
          f"qos_viol={np.mean([r['qos_violation_frac'] for r in rows]):.4f}")
```

A policy can read anything on `env.sim`. These are the most useful attributes:

| Attribute | Shape | Meaning |
|---|---|---|
| `sim.S`, `sim.U` | | number of sectors and UEs |
| `sim.t` | | simulated time in seconds since midnight |
| `sim.state` | `[S]` | cell state: 0 on, 1 deactivating, 2 asleep, 3 activating |
| `sim.sleep_level` | `[S]` | SM level (1..3) a sector is entering, in or leaving; 0 when on |
| `sim.on_air` | `[S]` | sectors UEs can attach to (on or activating) |
| `sim.serving` | `[U]` | serving sector of each UE, or −1 if in outage |
| `sim.backlog` | `[U]` | buffered bits per UE |
| `sim.last` | dict | metrics of the last step (see [Metrics reference](#metrics-reference)) |
| `sim.sector_offered_bps()` | `[S]` | expected offered load of the attached UEs |
| `sim.sector_backlog()` | `[S]` | total backlog of the attached UEs |
| `sim.sector_mean_sinr_db()` | `[S]` | mean wideband SINR of the attached UEs |
| `sim.best_sector_if_all_on()` | `[U]` | sector each UE would pick if every cell were on, which shows the demand hidden under sleeping cells |
| `sim.sinr_toward(ue_idx, sec_idx)` | `[P]` | SINR a UE would get from a given sector under the current interference |
| `sim.dep` | | deployment: site and sector positions, azimuths, buildings, placement |

[examples/run_baselines.py](examples/run_baselines.py) shows the full evaluation protocol we use: every hour of the day, simulated after a warm-up, aggregated into daily energy and QoS.

### Using the simulator without Gymnasium

`ORANSystemSimulator` has no RL dependencies. Use it directly when you want full control of the loop, or want to plug in a non-RL controller:

```python
import numpy as np
from oran_asm_sim import ORANSystemSimulator, SimConfig

cfg = SimConfig.from_dict({"geometry": {"layout": "rings", "n_rings": 1}})
sim = ORANSystemSimulator(cfg, seed=0)
sim.reset(seed=0, start_hour=9.0)
for _ in range(30):
    m = sim.step(np.full(sim.S, 2))          # commands, not action indices
print(m["power_total_w"], m["served_bps"] / 1e6, m["occupancy_sector"].mean(0))
```

`sim.step` returns the full metrics dict. Unlike the environment's `info`, it includes the per-sector and per-UE arrays.

`reset()` runs an always-on warm-up of `env.warmup_s` seconds (default 30 s) before returning, which fills buffers and the PF averages. This applies both to the simulator and to the environments. Set `warmup_s=0` to start from empty buffers.

### Defining your own observation and reward

The environments are thin wrappers around the simulator, so changing what an agent sees or optimises only needs a small subclass.

**Reward.** Override `reward(m)`, where `m` is the step's full metrics dict:

```python
class EnergyEfficiencyEnv(ORanASMEnv):
    def reward(self, m):
        ee = m["served_bps"] / max(m["power_total_w"], 1.0)        # bits per joule
        return float(np.log10(1 + ee) - 10.0 * m["outage_frac"])
```

**Observation (single agent).** Set `observation_space` in `__init__` and override `_obs()`:

```python
from gymnasium import spaces

class LoadOnlyEnv(ORanASMEnv):
    """Per sector: utilisation, offered load, cell state. Plus the hour of day."""
    def __init__(self, env_config=None, **kw):
        super().__init__(env_config, **kw)
        self.observation_space = spaces.Box(-1.0, 2.0, (self.S * 3 + 2,), np.float32)

    def _obs(self):
        sim, S = self.sim, self.S
        util = sim.last.get("util_sector", np.zeros(S))
        load = np.clip(sim.sector_offered_bps() / 500e6, 0, 2)
        state = sim.state / 3.0
        h = 2 * np.pi * (sim.t / 3600 % 24) / 24
        return np.concatenate([util, load, state, [np.sin(h), np.cos(h)]]).astype(np.float32)
```

**Observation (multi-agent).** Subclass `ORanASMMultiAgentEnv` and do the same thing. Set `self.observation_spaces` (a dict keyed by agent ID, `"oru_0"`, `"oru_1"`, ...) and `self.observation_space` in `__init__`, and override `_obs()` to return a dict keyed by agent ID. Use `self.sectors_of[i]` to select the sectors of O-RU `i`. The underlying single-agent env is available as `self.core`, and the simulator as `self.core.sim`. Override `step()` if you want per-agent rewards.

A subclass works anywhere the base class does, including in RLlib: `PPOConfig().environment(LoadOnlyEnv, env_config=...)`.

### Training with RLlib

```python
from ray.rllib.algorithms.ppo import PPOConfig
from oran_asm_sim import ORanASMEnv, ORanASMMultiAgentEnv
from oran_asm_sim.config import PRESETS

env_config = {**PRESETS["fast"], "env": {**PRESETS["fast"]["env"], "random_start": True, "seed": 0}}

# One central agent
cfg = PPOConfig().environment(ORanASMEnv, env_config=env_config)

# One agent per O-RU, sharing one policy
cfg = (PPOConfig()
       .environment(ORanASMMultiAgentEnv, env_config=env_config)
       .multi_agent(policies={"oru_policy"},
                    policy_mapping_fn=lambda agent_id, episode, **kw: "oru_policy"))
algo = cfg.build_algo()
```

`oran_asm_sim.register()` registers the environments as `"ORanASM-v0"` for `gym.make`, and as `"oran_asm"` / `"oran_asm_ma"` / `"oran_asm_graph"` for RLlib's string registry.

**Simulation cost and resolution:**

- The cost of a step scales with the number of backlogged UEs. Busy hours are about twice as slow as night hours.
- Keep `decision_interval_s / n_mini` at or below about 0.1 to 0.2 s. The queueing-delay QoS measure is not meaningful with multi-second mini-periods.

### Graph VDN with observation sharing

`ORanASMGraphEnv` (`oran_asm_sim/graph_env.py`) is a per-O-RU environment for value-decomposition training with message passing between neighbouring O-RUs. The trainer lives in `oran_asm_sim/vdn/` and the script is `examples/train_gnn_vdn.py`.

**Local observation of O-RU i:** `O_i = [Φ(i) | {Λ(x_j, s_ij, γ_ij) : j ∈ H_i} | U_ThptLim(i) | state(i)]`

- `Φ(i)` is the energy efficiency of the whole O-RU: its aggregate DL throughput divided by the power of its sectors (bits/J, log scale).
- `H_i` is the set of UEs associated with the O-RU. It includes the UEs served by its sectors, and, for a sector that is not on air, the UEs that would pick it as best server. Each UE contributes one row: estimated DL buffer `x_j` (log scale, where 1.0 is 1 Gb), CQI `s_ij` (TS 38.214 SINR thresholds, divided by 15), throughput `γ_ij`, and a one-hot of the sector it belongs to. The env returns the padded set (the top `max_ues` UEs by buffer) and a mask. The Q-network sums a learned per-UE embedding over the set (a DeepSet).
- `U_ThptLim(i)` is the per-sector utilisation (busy fraction), which shows how close each sector is to its throughput limit. Set `thpt_lim_feature=False` to drop it.
- `state(i)` is the per-sector cell state (one-hot: on / deactivating / asleep / activating) and command in force (one-hot: ACTIVE / SM1 / SM2 / SM3), plus `|H_i| / max_ues`. Set `oru_state_features=False` to drop it. With all features, the O-RU block has 29 values (EE, `|H_i|/K`, 3 utilisations, 12 state, 12 command).

**Sharing and latency.** Every O-RU broadcasts its local observation to its one-hop neighbours, which are the `max_neighbors` nearest O-RU sites, optionally limited to those within `neighbor_radius_m`. A broadcast takes `share_latency_s` (default 0.04) to arrive. An O-RU therefore acts on its own fresh observation and on its neighbours' observations as they were `share_latency_s` earlier.

The simulator resolves each decision step into `n_mini` scheduling mini-periods, so latency is modelled at that resolution:

- The latency is rounded up to `n = d·n_mini + m` mini-periods.
- The shared observation is snapshotted `m` mini-periods before the end of the step and delivered `d` steps later.
- With 1 s steps and the default `n_mini = 10`, 40 ms becomes 100 ms of staleness. Set `n_mini = 25` to model it exactly.
- `env.share_staleness_s` reports the modelled value.

**Q-network** (`GraphDRQNModule`, with parameters shared by all O-RUs):

```
h_i = ρ([Σ_{j∈H_i} λ(UE row j) | O-RU features])             DeepSet
m_i = max_{k∈N(i)} ψ([h_i | h̃_k])                            one GNN layer, max-pooled; h̃_k from k's stale observation
Q_i = Σ_sectors dueling-head(LSTM(ReLU(Lin([h_i | m_i]))))   recurrent, one head per sector (4 commands each)
```

![Graph VDN architecture](results/architecture.png)

`results/architecture.{pdf,png}` shows the network with its tensor shapes and parameter counts (about 61k with the defaults). The shapes are read from an instantiated `GraphDRQNModule`, so the figure matches the code; regenerate it with `python examples/plot_architecture.py --out results` (`--hidden`, `--max-ues`, `--max-neighbors` change the sizes).

**Ablations:**

| Variant (`--variant`) | Sharing / message passing | Mixer |
|---|---|---|
| `gnn_vdn` | yes | VDN: TD error on `Q_tot = Σ_i Q_i` and the team reward |
| `vdn_nomp` | no (`obs_sharing=False`, `graph(message_passing=False)`) | VDN |
| `gnn_iql` | yes | none: independent Q-learning, one TD error per O-RU (`training(mixer="none")`) |
| `iql_nomp` | no | none |

```python
from oran_asm_sim import ORanASMGraphEnv
from oran_asm_sim.vdn import VDNConfig

cfg = (VDNConfig()
       .environment(ORanASMGraphEnv, env_config={**env_config, "share_latency_s": 0.04})
       .training(mixer="vdn", replay_buffer_config={"storage_dtype": "float16"})
       .graph())                      # reads the observation layout from the env
algo = cfg.build_algo()
```

The joint replay buffer stores only each O-RU's own and shared observation per step. It rebuilds the neighbour blocks from the static neighbour index, so memory is about `capacity × n_oru × 2 × local_dim` values.

### RAN slicing

Three slices: **eMBB**, **URLLC** and **mMTC**, configured in `SimConfig.slicing` ([config.py](oran_asm_sim/config.py)). Slicing is off by default.

| | `slicing.enabled = False` (default) | `slicing.enabled = True` |
|---|---|---|
| UEs | all eMBB | `ue_share` per slice, default 1/3 each |
| PRBs | eMBB owns every PRB | `prb_share` per slice, default 1/3 each |

```python
env = ORanASMEnv({"slicing": {"enabled": True,
                              "prb_share": (0.6, 0.2, 0.2),      # eMBB, URLLC, mMTC: 60 / 20 / 20 % of the PRBs
                              "ue_share": (0.5, 0.3, 0.2)}})     # optional; default 1/3 each
# or by name: "prb_share": {"eMBB": 0.6, "URLLC": 0.2, "mMTC": 0.2}
```

Shares are fractions that must sum to 1. A slice that has UEs but would get 0 PRBs on some tier raises an error.

- **PRB partition (no slicing policy).** Every sector reserves a contiguous PRB range to each slice (eMBB lowest, then URLLC, then mMTC). The size is `prb_share × n_prb` of its tier, rounded by largest remainder; for example 60/20/20 % of 273 PRBs is 164/55/54. The partition is hard: a slice never uses another slice's PRBs, even when they are idle.
- **Scheduling.** The proportional-fair scheduler runs independently for each (sector, slice) pair, on that slice's PRBs only.
- **Energy and interference.** A sector's slices transmit concurrently. The sector is on air for the longest slice busy time. While several slices are busy, the power model sees a PRB load equal to the sum of their shares. Each slice's PRBs interfere with that slice's own activity.
- **Traffic.**
  - eMBB: the FTP model 3 of `traffic`.
  - URLLC: Poisson arrivals of 32-byte packets (TR 38.913 §7.9), `urllc_rate_pkts_per_s` = 20 per UE at the diurnal peak.
  - mMTC: one 32-byte packet every `mmtc_interval_s` = 2 h per device (ITU-R M.2412 connection-density traffic). mMTC devices are stationary sensors (`mmtc_static`).
- **URLLC latency.** Packets are queued per UE in a FIFO of `urllc_max_queue_pkts` packets; arrivals that do not fit are dropped. A packet's latency runs from its arrival to the end of its delivery, which is found on the scheduler's piecewise-linear service curve, with a floor of one slot of the serving carrier. QoS for a URLLC UE is violated while its head-of-line packet is older than `urllc_latency_budget_s` (1 ms).
- **mMTC connected devices.** mMTC devices attached to a cell: an on-air sector with RSRP ≥ `radio.rsrp_min_dbm`.

Per-step slicing KPIs are in `info` and `sim.last` (see the tables below) and in the visualiser, which adds a "RAN slice" UE colouring and URLLC / mMTC KPI tiles. Per-packet latencies of a step are in `sim.last["urllc_latency_samples_s"]`; concatenate them over steps for episode-level percentiles. The RL observation spaces are unchanged.

### Metrics reference

The `info` dict returned by `step()` contains these scalars:

| Key | Meaning |
|---|---|
| `time_s`, `hour`, `period` | simulated time, hour of day, mobility period name (`home`, `work`, `lunch`, `evening`) |
| `power_total_w`, `power_norm`, `energy_j` | network power, power divided by the all-on full-load power, energy over the step |
| `offered_bps`, `served_bps`, `backlog_bits` | traffic offered and served, total buffered bits |
| `qos_violation_frac` | fraction of UEs whose estimated queueing delay exceeds `traffic.delay_budget_s` |
| `outage_frac` | fraction of UEs with no usable cell (RSRP below `radio.rsrp_min_dbm`) |
| `drop_frac`, `blocked_frac` | traffic dropped on buffer overflow, and traffic offered by UEs in outage |
| `ue_tput_mean_bps`, `ue_tput_p5_bps` | mean and 5th-percentile throughput of eMBB UEs with data (all UEs without slicing) |
| `sleep_frac` | share of the controllable sectors' time spent asleep (SM1..SM3, excluding transitions) |
| `handovers`, `ho_mobility`, `ho_forced`, `ho_intra_site`, `ho_inter_site`, `ho_pingpong`, `ho_pingpong_frac`, `rlf`, `reconnects`, `ho_rate_per_ue_s` | handover statistics. A forced handover is caused by a sector going to sleep. |
| `slicing_enabled`, `n_ue_slice` | slicing on/off; UEs per slice `[3]` (eMBB, URLLC, mMTC) |
| `offered_slice_bps`, `served_slice_bps`, `drop_frac_slice`, `qos_violation_frac_slice` | the matching KPIs per slice `[3]` |
| `urllc_latency_mean_s`, `urllc_latency_p50_s`, `urllc_latency_p99_s`, `urllc_latency_max_s` | latency of the URLLC packets delivered in the step (NaN if none was delivered) |
| `urllc_latency_viol_frac`, `urllc_pkts_delivered`, `urllc_queued_pkts`, `urllc_hol_delay_max_s` | share of delivered packets over the 1 ms budget, packets delivered, packets still queued, oldest queued packet's age |
| `mmtc_devices`, `mmtc_connected`, `mmtc_connected_mean`, `mmtc_connected_frac`, `mmtc_connected_per_km2` | mMTC devices, connected (attached) devices at the end of the step and averaged over it, connected share, connection density over the study area |

`env.sim.last`, or the return value of `sim.step`, also holds these arrays:

| Key | Shape | Meaning |
|---|---|---|
| `power_sector_w` | `[S]` | power per sector |
| `util_sector` | `[S]` | PRB utilisation (busy-time fraction without slicing) |
| `util_slice_sector` | `[S, 3]` | busy-time fraction of each slice's PRBs |
| `n_ue_slice_sector` | `[S, 3]` | attached UEs per sector and slice |
| `urllc_latency_samples_s` | `[packets]` | latency of every URLLC packet delivered in the step |
| `sleep_frac_sector` | `[S]` | fraction of time asleep |
| `occupancy_sector` | `[S, 6]` | time fraction in: on, deactivating, SM1, SM2, SM3, activating |
| `served_sector_bps` | `[S]` | throughput served per sector |
| `n_ue_sector` | `[S]` | attached UEs per sector |
| `state_sector` | `[S]` | cell state at the end of the step |
| `ue_offered_bps`, `ue_served_bps` | `[U]` | offered and served rate per UE |
| `ho_out_sector`, `ho_in_sector` | `[S]` | handovers out of and into each sector |
| `power_tier_w`, `served_tier_bps`, `n_ue_tier` | `[n_tiers]` | power, throughput and attached UEs per tier (0 = macro, 1 = mmWave) |

---

## Model details

| Component | Module | Model |
|---|---|---|
| Geometry | `geometry.py`, `tools/fetch_osm_buildings.py` | A WGS-84 bbox, or a GeoJSON polygon, is projected to a local ENU frame. Building footprints are rasterised to a cached 5 m height grid, and the outdoor cells form the service area. A UE inside a footprint is indoor: it takes the LOS state of its nearest outdoor (facade) cell, and its O2I `d_2D-in` is the real distance to that facade. Named landmarks act as mobility communities. |
| LOS | `placement.py`, `channel.py` | Each site gets a cached voxel viewshed (radial sweep, antenna at roof + mast, UE at 1.5 m), and UE-to-site LOS is an O(1) lookup into it. It agrees with brute-force ray tracing on more than 95 % of samples (98 % on the default DTLA raster). |
| Path loss | `channel.py` | TR 38.901 UMa/UMi LOS/NLOS path loss using the geometric LOS state and per-site antenna heights, log-normal shadowing with AR(1) spatial correlation (Table 7.6.3.1-2), O2I low/high-loss and in-car penetration (7.4.3). |
| O-RUs and sectors | `geometry.py`, `power.py` | One O-RU per site, controlling 3 sectors at 30°/150°/270°, rotated per site by viewshed placement. Each sector has its own 4T4R RF chain (PA, analog front end, digital unit) and its own sleep state. |
| Scheduling | `scheduler.py`, `slicing.py` | Proportional fair per RBG (16 PRB, 273 PRB at 100 MHz / 30 kHz), with virtual-slot time-sharing and buffer draining; with slicing, independently per (sector, slice) on a static PRB partition. |
| Traffic | `traffic.py` | eMBB: 3GPP FTP model 3 (0.5 MB Poisson files), 24 h diurnal profile, per-UE lognormal activity. URLLC / mMTC: Poisson 32-byte packets. |
| MIMO | `channel.py` | 2x2 Rayleigh/Rician (K = 9 dB in LOS) per RBG, SVD precoding, wideband rank adaptation (1 or 2 layers), TS 38.214 CQI mapping. |
| Placement | `placement.py` | Candidates are rooftop cells on building edges that face the service area, keeping the tallest roof per 40 m cell (up to 1200). A greedy loop adds the site that increases LOS-visible service area the most. Each site's azimuth is rotated to cover what it sees, and its downtilt aims 250 m out. The result is cached: about 10 s the first time, about 0.05 s afterwards. |
| Power and ASMs | `power.py` | Usman et al. (CCNC 2025), Eq. (2)/(4)/(5)/(6): scaling exponents from Tables II/III, deactivation sets from Table VI, ASM timing from Table I. Reproduces Table VII exactly. |
| Mobility | `mobility.py` | Hsu et al. (INFOCOM 2007) time-variant community model: normal and concentration movement periods, local/roaming Markov chain, random-direction epochs, POI communities (Sec. V extension). |

### HetNet topology

Configured in `SimConfig.hetnet` ([config.py](oran_asm_sim/config.py)). Each tier is a `TierConfig` whose fields override `RadioConfig` for that tier's sectors; UE-side, MIMO, CQI, shadowing and handover parameters are shared from `radio`.

| | Macro (`hetnet.macro`) | mmWave (`hetnet.small`) |
|---|---|---|
| Sites | `round(n_layout_sites / mmwave_per_macro)` tri-sector sites (at least 1; `mmwave_per_macro = 6`), 25 m or roof + mast | the `geometry.layout` sites; any within `macro_exclusion_m` (50 m) of a macro are dropped |
| Carrier / BW | 6 GHz, 40 MHz (widened from 20 MHz for busy-hour capacity) | 35 GHz, 100 MHz |
| Numerology | μ = 1: 30 kHz SCS, 0.5 ms slot, 106 PRB (TS 38.101-1) | μ = 3: 120 kHz SCS, 0.125 ms slot, 66 PRB (TS 38.101-2) |
| RBG / overhead | 16 PRB (7 RBGs), 14 % (FR1) | 8 PRB (9 RBGs), 18 % (FR2) |
| TX power | 49 dBm per sector (33 dBm/MHz), 4 chains | 35 dBm per sector (15 dBm/MHz), 2 chains |
| Path loss | TR 38.901 UMa | TR 38.901 UMi street canyon |
| Antenna | 17 dBi, 65°/10°, 6° downtilt | 26 dBi (8×8 panel: 8 dBi element + 18 dB array gain), 65°/10°, tilt aimed at `tilt_ground_m` |
| Sleep control | none: always on, not an agent | per sector, commands 0–4 |

- **Macro placement.** A single macro sits at the area centre. Several are placed as the generators of a centroidal Voronoi tessellation of the study area (k-means++ then Lloyd's algorithm on an area grid, seed `macro_layout_seed`), so each covers an umbrella cell of about equal area. The macros come first in the site list (`dep.site_tier == 0`). Override the count with `n_macro` or the positions with `macro_latlons=[(lat, lon), ...]`.
- **Separate carriers.** Interference is intra-tier only. Each tier has its own PRB grid (padded to a common RBG axis), slot length, noise per PRB (+6 dB at 120 kHz), O2I penetration loss at its own frequency, and power model.
- **Cell selection** is max RSRP per RE over cells that are on and above `rsrp_min_dbm`, plus the tier's `rsrp_offset_db` (cell range expansion bias: 10 dB for mmWave, 0 dB for the macro), with `ho_hysteresis_db`.
- **Power.** Each tier runs the Usman et al. model with its own bandwidth, chain count and per-chain PA output. At full load the macro draws about 194 W per sector (idle 92 W, SM1 15 W, SM4 4 W) and an mmWave sector about 121 W (idle 80 W, SM1 50 W, SM2 22 W, SM3 14 W, SM4 8 W). In sleep, the components that stay on are evaluated at the active-idle operating point (`PowerConfig.sleep_component_load = "idle"`). The paper's Table VII convention (`"reference"`, still the homogeneous default) counts them at full load, which for the low-PA-power mmWave O-RU would put SM1 above active-idle. The model was calibrated for a sub-6 GHz 4T4R O-RU, so the mmWave numbers are an extrapolation. Override them per tier with `TierConfig.power` (a dict of `PowerConfig` fields).

### Power model (per sector, 4T4R, Table V operating point)

| State | RF unit | Digital | Total | Paper Table VII |
|---|---|---|---|---|
| Full load | 365 W | 32 W | 397 W | 365 / 32 / 397 |
| SM1 | 61 | 27 | 88 | 60–61 / 25–27 / 88 |
| SM2 | 25 | 15 | 40 | 23–25 / 13–15 / 40 |
| SM3 | 18 | 10 | 28 | 16–18 / 8–10 / 28 |
| SM4 | 10 | 5 | 15 | 8–10 / 3–5 / 15 |

Active power follows Eq. (2), with streams and modulation taken from what the scheduler actually used. The PA follows Eq. (6) with `η(P_T) = η_max (P_T/P_max)^0.5` plus a 10 W bias per chain, and `η_max` is calibrated to a 291 W PA at full load (4 × 40 W). Active-idle power is about 172 W.

Energy per mini-period is `busy·P_active(load=1) + idle·P_idle` for an active sector, `P_SMk` for a sleeping one, and `P_trans` during the Table I deactivation / activation times. The busy time comes from the scheduler, and `P_trans` is the mean of the active-idle and SMk powers. The SM4 row is kept only to check the calibration against Table VII; SM4 is not an action.

**Calibration caveat.** The paper does not publish the individual P_i,ref values. The values in `power.py::_COMPONENTS` are calibrated to reproduce Table VII. Components that Table VI never switches off (feedback VCO, control, network) carry the residual sleep power, and in SM4 they are scaled by a retention factor so that the total matches the SM4 row. You can check the calibration with `ORUPowerModel(...).table_vii()`.

---

## Presets and speed

Timings are from a 2-core cloud VM with numpy 2, running a single process.

| Preset | Layout | Sites / sectors / UEs | ms per 1 s step (night / busy hour) |
|---|---|---|---|
| `dtla_full` (default) | 8 macros + 44 viewshed-placed mmWave sites | 52 / 156 / 1560 | ~70 / ~150 |
| `dtla_hex` | 8 macros + hex fill, geometric LOS | 53 / 159 / 1590 | ~75 / ~130 |
| `dtla_19site` | 3 macros + 19-site rings | 22 / 66 / 660 | ~30 / ~65 |
| `fast` | 7-site rings (macro + 6), 5 mini-periods, 300-step episodes | 7 / 21 / 210 | ~8 / ~20 |

MIMO fading and CQI are only computed for UEs with data, so cost scales with the number of backlogged UEs. RLlib parallelises across env runners.

---

## Baseline results

> **Outdated.** These numbers were produced with the earlier action model (opportunistic SM1..SM3 inside an active cell, plus SM4 switch-off). Re-run `examples/run_baselines.py` for the current ACTIVE / SM1..SM3 hand-off model.

These are the results of `python examples/run_baselines.py` (seed 7) on the default HetNet: 8 always-on macro O-RUs (40 MHz) and 44 viewshed-placed mmWave O-RUs over the **synthetic** city (156 sectors, 1560 UEs, 10 dB mmWave CRE). Each hour of the day is simulated for 60 s at 1 s / 100 ms resolution, after a 20 s always-on warm-up. Daily energy is the sum of the hourly mean power. The policies only act on the mmWave sectors.

| Policy | kWh/day (macro + mmWave) | Saving | UEs over delay budget (mean / busy hour) | Outage | UE tput mean / p5 | HO per UE-hour (forced) |
|---|---|---|---|---|---|---|
| Always on (no ASM) | 384 (111 + 273) | – | 15.8 % / 27.4 % | 17.0 % | 4.22 / 0.157 Mb/s | 9.4 (0 %) |
| Opportunistic SM1 | 319 (111 + 208) | 16.9 % | 15.8 % / 27.2 % | 17.0 % | 4.24 / 0.157 Mb/s | 9.1 (0 %) |
| Opportunistic SM2 | 260 (111 + 149) | 32.2 % | 15.8 % / 27.3 % | 17.0 % | 4.24 / 0.160 Mb/s | 9.4 (0 %) |
| Opportunistic SM3 | 278 (111 + 167) | 27.5 % | 15.9 % / 26.9 % | 17.0 % | 4.22 / 0.154 Mb/s | 9.2 (0 %) |
| Threshold SM4 + SM2 | 237 (112 + 124) | 38.3 % | 17.7 % / 28.8 % | 17.2 % | 4.08 / 0.169 Mb/s | 19.2 (39 %) |

`results/kpis_hourly.png` shows energy per hour, handovers, outage and UE throughput per hour of the day; `results/hourly.csv` holds the same data as a table.

- **Energy.** The macros draw a near-constant 4.6 kW (111 kWh/day), which no policy can touch. SM2 still beats SM3 for the reason given below. Threshold SM4 more than halves the mmWave energy but doubles the handovers (39 % of them forced by cells switching off) and adds about 2 points of QoS violation.
- **Macro bandwidth.** The macro carrier was widened from 20 to 40 MHz for busy-hour capacity. About half the attached UEs are indoor, where 35 GHz cannot reach, so they sit on the macros. With 20 MHz, 31 % of UEs were over the delay budget (44 % in the busy hour) and 58 % of offered traffic was served. Adding macros (1 per 3 or 1 per 2 mmWave sites) made QoS *worse*, because they cover more indoor UEs and pull UEs off mmWave cells. Densifying mmWave to 120 sites helped modestly at 2.5× the power. Spreading 49 dBm over twice the PRBs lowers the RSRP per RE by 3 dB, which raised the outage from 14 % to 17 %.
- **Served traffic** is 69 % of offered. Most of the gap is traffic offered by UEs in outage (`blocked_frac`) and by attached UEs below the lowest CQI (next bullet). The homogeneous 3.5 GHz network served 97 % with 0.5 % over budget, at 708 kWh/day.
- **5th-percentile throughput is 0 at night.** The coverage threshold (`radio.rsrp_min_dbm = -130` dBm/RE) is below the lowest CQI: noise per RE is about −120 dBm at 30 kHz and −114 dBm at 120 kHz. So some attached UEs sit below −6.7 dB SINR and are never served. At night they are more than 5 % of the UEs with data. The 10 dB CRE adds to this by pulling some UEs onto weak mmWave links.

For comparison, the homogeneous 3.5 GHz network (`hetnet.enabled=False`, 45 sites, 135 sectors, 1350 UEs, earlier version of the simulator):

| Policy | kWh/day | Saving | UEs over delay budget (mean / busy hour) | Outage | Wake latency |
|---|---|---|---|---|---|
| Always on (no ASM) | 708 | – | 0.46 % / 1.25 % | 2.66 % | – |
| Opportunistic SM1 | 499 | 29.5 % | 0.47 % / 1.30 % | 2.66 % | 0.02 ms |
| Opportunistic SM2 | 387 | 45.4 % | 0.45 % / 1.35 % | 2.67 % | 0.31 ms |
| Opportunistic SM3 | 446 | 37.0 % | 0.47 % / 1.30 % | 2.67 % | 2.66 ms |
| Threshold SM4 + SM2 | 377 | 46.9 % | 0.50 % / 1.37 % | 2.75 % | 0.30 ms |

SM3 saves *less* than SM2. With a 20 ms SSB period, each idle gap pays 10 ms of SM3 transitions at transition power, while SM2 pays only 1 ms, so SM2's lower transition overhead outweighs SM3's lower sleep power.

![hourly KPIs](results/kpis_hourly.png)
![placement](results/placement.png)
![daily profile](results/daily_profile.png)
![map](results/dtla_map.png)

---

## Assumptions and limitations

Read these before publishing results from the simulator.

- **Downlink only.** TDD is modelled as a DL fraction. There is no UL traffic and no UL power.
- **HetNet coverage and load balance.** With 8 macros at 20 MHz, about 16 % of UEs were in outage at noon with every cell on and about 18 % with every mmWave cell in SM4; a single macro gave 26 % / 41 %. The default 40 MHz macros raise the outage to about 17 % (3 dB lower RSRP per RE). The remaining outage is deep indoor: 35 GHz O2I loss shuts out the mmWave tier and 6 GHz high-loss buildings are hard to reach. With 20 MHz macros and 0 dB CRE, max-RSRP selection put about 70 % of attached UEs on the macros, which congested (52 % of UEs over the delay budget at noon). The defaults (10 dB mmWave CRE, 40 MHz macros) bring the busy-hour QoS violations to about 27 %, at the cost of about 17 % outage (see [Baseline results](#baseline-results)).
- **Outage (homogeneous network).** About 2.5–5 % of UEs are in outage (RSRP < −130 dBm/RE). These are deep-indoor UEs (half of buildings are high-loss IRR glass) that a 3.5 GHz macro-only grid cannot reach. With imported geometry, a UE is indoor exactly when it is inside a footprint; without geometry, 80 % of paused UEs are indoor. Their traffic counts as `blocked_frac`. Tune `radio.paused_indoor_prob`, `radio.high_loss_building_prob` or `radio.rsrp_min_dbm` to change this.
- **Link abstraction.** Ideal CSI, single-user MIMO and no HARQ timeline. Goodput = CQI efficiency × (1 − BLER target). Interferers are treated as spatially white, with per-RBG on/off activity driven by each sector's last utilisation.
- **CQI thresholds** are the commonly used AWGN 10 %-BLER switching points, not a 3GPP-normative table.
- **No wrap-around.** The area is real and finite, so edge sites see less interference.
- **Flat terrain.** Building heights are above ground and there is no elevation model (DTLA has about 30 m of relief on Bunker Hill). Viewsheds are 2.5-D on a 5 m raster and do not model reflections or diffraction. Beyond `viewshed_radius_m` (800 m for placed sites, 1500 m for hex sites), links are treated as NLOS.
- **Idle gaps** inside a mini-period are analytic: gaps are delimited by SSB occasions and traffic bursts, and each gap is assumed to have the mean length.
- **Mobility deviations.** UEs move through building footprints, and those inside one are indoor; the original paper keeps UEs outdoors. A UE that starts a local epoch outside its community walks or drives there instead of teleporting, which keeps handovers physical. POI coordinates are approximate.
- **Slicing.** The PRB partition is static and strict (no sharing of idle PRBs, no slicing policy), and every slice has the same numerology as its carrier. URLLC latency is the queueing plus transmission delay of the fluid scheduler, at least one slot. It does not include HARQ retransmissions, processing time, waiting for a DL slot in the TDD pattern, or uplink scheduling, and packets arriving within a mini-period are treated as arriving at its start. mMTC devices use the same UE radio as other UEs (no coverage enhancement or power class), and "connected" means attached to a cell.
- **Eq. (5)** analog node scaling is implemented as printed in the paper. It is the identity at the 5 nm reference, so the default results do not depend on it.

---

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
results/           baseline outputs and figures
```
