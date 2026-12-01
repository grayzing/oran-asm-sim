# Graph VDN with observation sharing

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

![Graph VDN architecture](../results/architecture.png)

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

## Converting old checkpoints

VDN / GNN-VDN checkpoints trained with the earlier 5-command model (opportunistic SM1..SM3 plus SM4) can be converted to the current action and observation sizes:

```bash
python tools/convert_checkpoint.py results/gnn_vdn/gnn_vdn/checkpoint     # writes ..._sm123
```

The converter drops the SM4 Q-head entries and the `cmd4` observation columns, and keeps the Q-values of commands 0..3 exactly. It also rewrites the spaces and `obs_layout` stored in the checkpoint and slices the Adam state, so `Algorithm.from_checkpoint` can resume training. Commands 1..3 now mean something different, so treat a converted network as a warm start rather than a trained policy.
