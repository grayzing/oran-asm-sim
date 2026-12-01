# RAN slicing

Three slices: **eMBB**, **URLLC** and **mMTC**, configured in `SimConfig.slicing` ([config.py](../oran_asm_sim/config.py)). Slicing is off by default.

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
