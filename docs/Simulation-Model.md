# Simulation model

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


## Components

| Component | Module | Model |
|---|---|---|
| Geometry | `geometry.py`, `tools/fetch_osm_buildings.py` | A WGS-84 bbox, or a GeoJSON polygon, is projected to a local ENU frame. Building footprints are rasterised to a cached 5 m height grid, and the outdoor cells form the service area. A UE inside a footprint is indoor: it takes the LOS state of its nearest outdoor (facade) cell, and its O2I `d_2D-in` is the real distance to that facade. Named landmarks act as mobility communities. |
| LOS | `placement.py`, `channel.py` | Each site gets a cached voxel viewshed (radial sweep, antenna at roof + mast, UE at 1.5 m), and UE-to-site LOS is an O(1) lookup into it. It agrees with brute-force ray tracing on more than 95 % of samples (98 % on the default DTLA raster). |
| Path loss | `channel.py` | TR 38.901 UMa/UMi LOS/NLOS path loss using the geometric LOS state and per-site antenna heights, log-normal shadowing with AR(1) spatial correlation (SF correlation distance, Table 7.5-6 Part-1), O2I low/high-loss and in-car penetration (7.4.3). |
| O-RUs and sectors | `geometry.py`, `power.py` | One O-RU per site, controlling 3 sectors at 30°/150°/270°, rotated per site by viewshed placement. Each sector has its own 4T4R RF chain (PA, analog front end, digital unit) and its own sleep state. |
| Scheduling | `scheduler.py`, `slicing.py` | Proportional fair per RBG (16 PRB, 273 PRB at 100 MHz / 30 kHz), with virtual-slot time-sharing and buffer draining; with slicing, independently per (sector, slice) on a static PRB partition. |
| Traffic | `traffic.py` | eMBB: 3GPP FTP model 3 (0.5 MB Poisson files), 24 h diurnal profile, per-UE lognormal activity. URLLC / mMTC: Poisson 32-byte packets. |
| MIMO | `channel.py` | 2x2 Rayleigh/Rician (K = 9 dB in LOS) per RBG, SVD precoding, wideband rank adaptation (1 or 2 layers), TS 38.214 CQI mapping. |
| Placement | `placement.py` | Candidates are rooftop cells on building edges that face the service area, keeping the tallest roof per 40 m cell (up to 1200). A greedy loop adds the site that increases LOS-visible service area the most. Each site's azimuth is rotated to cover what it sees, and its downtilt aims 250 m out. The result is cached: about 10 s the first time, about 0.05 s afterwards. |
| Power and ASMs | `power.py` | Usman et al. (CCNC 2025), Eq. (2)/(4)/(5)/(6): scaling exponents from Tables II/III, deactivation sets from Table VI, ASM timing from Table I. Reproduces Table VII exactly. |
| Mobility | `mobility.py` | Hsu et al. (INFOCOM 2007) time-variant community model: normal and concentration movement periods, local/roaming Markov chain, random-direction epochs, POI communities (Sec. V extension). |

## HetNet topology

Configured in `SimConfig.hetnet` ([config.py](../oran_asm_sim/config.py)). Each tier is a `TierConfig` whose fields override `RadioConfig` for that tier's sectors; UE-side, MIMO, CQI, shadowing and handover parameters are shared from `radio`.

| | Macro (`hetnet.macro`) | mmWave (`hetnet.small`) |
|---|---|---|
| Sites | `round(n_layout_sites / mmwave_per_macro)` tri-sector sites (at least 1; `mmwave_per_macro = 6`), 25 m or roof + mast | the `geometry.layout` sites; any within `macro_exclusion_m` (50 m) of a macro are dropped |
| Carrier / BW | 6 GHz, 40 MHz (widened from 20 MHz for busy-hour capacity) | 35 GHz, 100 MHz |
| Numerology | μ = 1: 30 kHz SCS, 0.5 ms slot, 106 PRB (TS 38.101-1) | μ = 3: 120 kHz SCS, 0.125 ms slot, 66 PRB (TS 38.101-2) |
| RBG / overhead | 16 PRB (7 RBGs), 14 % (FR1) | 8 PRB (9 RBGs), 18 % (FR2) |
| TX power | 49 dBm per sector (33 dBm/MHz), 4 chains | 35 dBm per sector (15 dBm/MHz), 2 chains |
| Path loss | TR 38.901 UMa | TR 38.901 UMi street canyon |
| Antenna | 17 dBi, 65°/10°, 6° downtilt | 26 dBi (8×8 panel: 8 dBi element + 18 dB array gain), 65°/10°, tilt aimed at `tilt_ground_m` |
| Sleep control | none: always on, not an agent | per sector, commands 0–3 (ACTIVE, SM1–SM3) |

- **Macro placement.** A single macro sits at the area centre. Several are placed as the generators of a centroidal Voronoi tessellation of the study area (k-means++ then Lloyd's algorithm on an area grid, seed `macro_layout_seed`), so each covers an umbrella cell of about equal area. The macros come first in the site list (`dep.site_tier == 0`). Override the count with `n_macro` or the positions with `macro_latlons=[(lat, lon), ...]`.
- **Separate carriers.** Interference is intra-tier only. Each tier has its own PRB grid (padded to a common RBG axis), slot length, noise per PRB (+6 dB at 120 kHz), O2I penetration loss at its own frequency, and power model.
- **Cell selection** is max RSRP per RE over cells that are on and above `rsrp_min_dbm`, plus the tier's `rsrp_offset_db` (cell range expansion bias: 10 dB for mmWave, 0 dB for the macro), with `ho_hysteresis_db`.
- **Power.** Each tier runs the Usman et al. model with its own bandwidth, chain count and per-chain PA output. At full load the macro draws about 194 W per sector (idle 92 W, SM1 15 W, SM4 4 W) and an mmWave sector about 121 W (idle 80 W, SM1 50 W, SM2 22 W, SM3 14 W, SM4 8 W). In sleep, the components that stay on are evaluated at the active-idle operating point (`PowerConfig.sleep_component_load = "idle"`). The paper's Table VII convention (`"reference"`, still the homogeneous default) counts them at full load, which for the low-PA-power mmWave O-RU would put SM1 above active-idle. The model was calibrated for a sub-6 GHz 4T4R O-RU, so the mmWave numbers are an extrapolation. Override them per tier with `TierConfig.power` (a dict of `PowerConfig` fields).

## Power model (per sector, 4T4R, Table V operating point)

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
