# oran_asm_sim wiki

`oran_asm_sim` is a vectorised (numpy) downlink system-level simulator for studying **O-RU sleep control with the 3GPP Advanced Sleep Modes (SM1 to SM3)**. Each site hosts one O-RU, and each O-RU controls the power states of its three sectors. A controller chooses a sleep command for every sector once per decision step, and the simulator returns the energy used and the QoS cost of that choice.

See the [README](../README.md) for a short overview, installation and a quick start.

## Pages

| Page | Read it for |
|---|---|
| [Getting started](Getting-Started.md) | Installation, building data, a first episode, ready-made scripts |
| [Simulation model](Simulation-Model.md) | How a step works, the sleep commands and hand-offs, HetNet tiers, channel, scheduler, power model |
| [Environments and agents](Environments-and-Agents.md) | Single-agent and multi-agent envs, custom observations and rewards, RLlib |
| [Configuration](Configuration.md) | Config sections, presets, seeds, your own study area and buildings, site layouts, caches |
| [Visualiser (GUI)](Visualiser-GUI.md) | The browser visualiser: launching, panels, layers, controls, custom policies, HTTP API |
| [Policies and evaluation](Policies-and-Evaluation.md) | Writing a policy, the simulator API, the evaluation protocol, baseline results |
| [Graph VDN](Graph-VDN.md) | Per-O-RU observation sharing with latency, the DeepSet + GNN + DRQN network, ablations, checkpoint conversion |
| [RAN slicing](RAN-Slicing.md) | eMBB / URLLC / mMTC slices, PRB partition, per-slice traffic and KPIs |
| [Metrics reference](Metrics-Reference.md) | Every key in `info` and `sim.last` |
| [Assumptions and limitations](Assumptions-and-Limitations.md) | What the model leaves out; read before publishing results |
