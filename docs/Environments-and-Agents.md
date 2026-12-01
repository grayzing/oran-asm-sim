# Environments and agents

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


## Defining your own observation and reward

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

## Training with RLlib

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
