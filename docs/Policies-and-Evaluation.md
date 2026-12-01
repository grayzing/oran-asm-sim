# Policies and evaluation

## Writing and evaluating a policy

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
| `sim.last` | dict | metrics of the last step (see [Metrics reference](Metrics-Reference.md)) |
| `sim.sector_offered_bps()` | `[S]` | expected offered load of the attached UEs |
| `sim.sector_backlog()` | `[S]` | total backlog of the attached UEs |
| `sim.sector_mean_sinr_db()` | `[S]` | mean wideband SINR of the attached UEs |
| `sim.best_sector_if_all_on()` | `[U]` | sector each UE would pick if every cell were on, which shows the demand hidden under sleeping cells |
| `sim.sinr_toward(ue_idx, sec_idx)` | `[P]` | SINR a UE would get from a given sector under the current interference |
| `sim.dep` | | deployment: site and sector positions, azimuths, buildings, placement |

[examples/run_baselines.py](../examples/run_baselines.py) shows the full evaluation protocol we use: every hour of the day, simulated after a warm-up, aggregated into daily energy and QoS.

## Using the simulator without Gymnasium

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

![hourly KPIs](../results/kpis_hourly.png)
![placement](../results/placement.png)
![daily profile](../results/daily_profile.png)
![map](../results/dtla_map.png)
