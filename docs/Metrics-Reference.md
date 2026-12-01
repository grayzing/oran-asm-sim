# Metrics reference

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
