# Visualiser (GUI)

`python -m oran_asm_sim.gui` opens an interactive map of a scenario in your browser. Use it to:

- check imported geometry: the building raster against the source footprints, and the viewsheds against brute-force ray tracing;
- see which sector each UE is attached to, and why;
- watch sector load, cell states and power change over time;
- step the simulation by hand under a baseline, random, manual or custom policy.

It needs nothing beyond the simulator's own dependencies (numpy, scipy). The server is a standard-library `ThreadingHTTPServer` in [oran_asm_sim/gui/server.py](../oran_asm_sim/gui/server.py), and the UI is a single canvas page, [oran_asm_sim/gui/static/index.html](../oran_asm_sim/gui/static/index.html), with no external scripts.

## Launching

```bash
python -m oran_asm_sim.gui                                             # default DTLA scenario (preset dtla_full)
python -m oran_asm_sim.gui --preset fast --hour 18 --warmup 5          # small scenario, start at 18:00
python -m oran_asm_sim.gui --buildings data/ucr_buildings.geojson --fit-bbox
python -m oran_asm_sim.gui --buildings my.geojson --bbox 34.036 -118.270 34.062 -118.230
python -m oran_asm_sim.gui --config my_cfg.json --set env.n_ues=500 --set geometry.layout=fill
python -m oran_asm_sim.gui --policy my_pkg.my_mod:MyPolicy             # extra policy in the dropdown
```

On start, the server builds the scenario, runs `reset()` (including the always-on warm-up), prints the build and warm-up times, and opens `http://127.0.0.1:8765/` in your browser. Press <kbd>Ctrl</kbd>+<kbd>C</kbd> to stop it. The first build of a new geometry takes about 10 s; after that it comes from the cache (see [Configuration](Configuration.md#using-your-own-study-area-and-buildings)).

### Command-line options

| Option | Default | Meaning |
|---|---|---|
| `--preset NAME` | `dtla_full` | Starting configuration, one of `PRESETS` (see [Presets and speed](Configuration.md#presets-and-speed)). |
| `--config FILE` | | JSON file with a partial `SimConfig` dict, merged section by section over the preset. |
| `--buildings FILE` | | Building GeoJSON or Overpass JSON. Sets `geometry.buildings_geojson`. |
| `--bbox S W N E` | | Study area in WGS-84 degrees (`geometry.bbox`). It must lie inside the building file. |
| `--fit-bbox` | off | Use the building file's extent as the study area. Ignored if `--bbox` is given. |
| `--set SEC.KEY=VALUE` | | Extra config override; repeatable. The value is parsed as JSON when possible (`--set env.n_ues=500`, `--set radio.scenario=UMi`, `--set "geometry.bbox=[34.04,-118.26,34.06,-118.24]"`), otherwise kept as a string. |
| `--seed N` | `0` | Episode seed (`env.seed`). |
| `--hour H` | `env.start_hour` | Start hour of day. |
| `--warmup S` | `env.warmup_s` | Length of the always-on warm-up in seconds. Use a small value for a faster start. |
| `--policy MODULE:ATTR` | | Extra policy for the dropdown; repeatable. The first one given is selected at start. |
| `--host` / `--port` | `127.0.0.1` / `8765` | Address to bind. |
| `--no-browser` | off | Do not open a browser tab (for example over SSH). |

Overrides apply in this order: preset, then `--config`, then `--buildings` / `--bbox` / `--fit-bbox`, then `--warmup`, then each `--set`, then `--seed`.

If the building file does not overlap `geometry.bbox`, the visualiser prints both extents and stops, with a hint to pass `--fit-bbox` or `--bbox`.

**Remote machines.** The server binds to `127.0.0.1` by default. To view a GUI running on a remote host, forward the port rather than binding to `0.0.0.0`:

```bash
ssh -L 8765:127.0.0.1:8765 user@host 'cd somnus && python -m oran_asm_sim.gui --no-browser'
```

The server has no authentication, so only expose it on networks you trust.

## The window

The map fills the left side. The right side has these panels, from top to bottom.

### Controls

| Control | What it does |
|---|---|
| **Step** | Advance one decision step (`env.decision_interval_s`, 1 s by default) under the selected policy. |
| **Step ×N** / **N** | Advance N steps in one request (1 to 3600). The history charts get one point per step. |
| **▶ Play** | Step repeatedly until paused or the episode ends (`env.episode_steps`). |
| **Policy** | Policy used for the next steps (see [Policies](#policies)). |
| **Seed**, **Hour**, **Reset** | Start a new episode with that seed and start hour. This reruns the warm-up. |

The time per step is shown next to the controls, which is a quick way to judge the cost of a scenario.

### Inspector

Shows details of what you clicked on the map.

**A UE.** Its slice, position, indoor / in-car / vehicle flags, backlog, offered and served rate, wideband SINR and handover count. A table lists the best sectors by the cell-selection metric (RSRP plus the tier's CRE offset), with RSRP, metric, on-air status, LOS, distance and the SINR the UE would get from each. The serving sector is highlighted. The inspector also says why the UE is attached where it is: to the best metric, held there by the handover hysteresis, or in outage because no on-air sector is above `radio.rsrp_min_dbm`. For an indoor UE, the facade cell that sets its LOS state and its indoor distance are shown.

**A site.** Its tier, antenna height, roof height, the share of the service area its viewshed sees, and a table of its sectors (state, command, utilisation, UEs, served throughput, power). For a controllable (mmWave) site there are **ACTIVE / SM1 / SM2 / SM3** buttons for the whole site and for each sector. Macro sectors are always on, so their buttons are disabled.

**Check viewshed vs ray-trace** samples 3000 random outdoor cells within the viewshed radius of the selected site, and compares the cached voxel viewshed with `BuildingRaster.los_raytrace`. It reports the agreement and the counts of cells that only one method sees, and marks the disagreeing cells on the map. Agreement is usually above 95 %. Low agreement points to a raster or height problem in the imported geometry.

### Layers

| Layer | What it shows |
|---|---|
| Building heights | The 5 m height raster the simulator uses. |
| Source footprints | The original polygons from the building file, drawn over the raster, so you can spot rasterisation, height and projection errors. |
| LOS coverage | Number of sites with LOS to each outdoor cell, for the tier chosen under **Coverage tier** (or all tiers). Red cells see no site. |
| Selected viewshed | The cached viewshed of the clicked site. |
| Sectors | Sector wedges, coloured by **Sector colour**. |
| UE→site links | A line from each UE to its serving site. |
| UEs | UE dots, coloured by **UE colour**. |
| POIs | The mobility communities (named landmarks). |
| Site ids | Site index labels. |
| Show macro tier | Hide this to see only the mmWave sites. |

**Sector colour** can be the cell state (on, deactivating, SM1 to SM3, activating), the command in force, utilisation (busy fraction), attached UEs, offered load, served throughput, offered/served ratio, power, or mean UE SINR.

**UE colour** can be the serving site, LOS/NLOS to the serving sector (indoor UEs take the LOS state of their facade cell), throughput, offered load, backlog, wideband SINR, or RAN slice.

### Network KPIs

The scalar metrics of the last step: reward, total power and `power_norm`, mmWave and macro power, offered and served traffic, QoS violations, outage, dropped and blocked traffic, sleep fraction, backlog, mean and 5th-percentile UE throughput, handovers, forced handovers and RLFs. QoS violation above 5 % and outage above 1 % are highlighted. With [RAN slicing](RAN-Slicing.md) enabled, URLLC latency and mMTC connection tiles are added. See the [Metrics reference](Metrics-Reference.md) for definitions.

### History

Sparklines over the steps taken since the last reset or **clear**: total and mmWave power; offered and served traffic; QoS violation, outage and sleep fraction.

### Busiest sectors

The 10 busiest sectors, ranked by utilisation, offered load, attached UEs or backlog. Click a row to select that sector.

### Geometry

Number of buildings rasterised, raster size and resolution, maximum height, outdoor share (the service area), the share of the service area with LOS to at least one site of each tier, and, for viewshed placement, the number of candidates, the number of greedy picks and the coverage curve (LOS-visible service area against the number of sites placed). Without a building raster it shows the LOS model in use instead.

## Mouse and keyboard

| Input | Action |
|---|---|
| Drag | Pan |
| Scroll | Zoom around the cursor |
| Hover | Tooltip for the UE or sector under the cursor |
| Click | Select a UE, site or sector |
| <kbd>Space</kbd> | Step once |
| <kbd>Shift</kbd>+<kbd>Space</kbd> | Step N |
| <kbd>P</kbd> | Play / pause |
| <kbd>F</kbd> | Fit the view to the study area |
| <kbd>0</kbd> to <kbd>3</kbd> | Command the selected site or sector: ACTIVE, SM1, SM2, SM3 |
| <kbd>Esc</kbd> | Clear the selection |

Keyboard shortcuts are ignored while a text box or dropdown has focus.

## Policies

The dropdown always contains:

| Policy | Behaviour |
|---|---|
| `always-on` | `AlwaysOn`: every sector ACTIVE. |
| `all SM1` / `all SM2` / `all SM3` | `FixedASM(k)`: every controllable sector in SMk. |
| `threshold SM3` | `LoadThresholdSleep()`: SM3 for sectors that at most 4 UEs would pick as best server and whose offered load is below 20 Mb/s; ACTIVE otherwise. |
| `random` | A random valid action every step. |
| `manual` | Holds the commands you set with the inspector buttons or the <kbd>0</kbd>–<kbd>3</kbd> keys. |

The baselines are defined in [oran_asm_sim/baselines.py](../oran_asm_sim/baselines.py).

**Manual control.** Setting a command switches the policy to `manual`, starting from the commands currently in force, so you can take over from any policy mid-episode. Commands persist until you change them. Commands not in `env.action_set` are rejected.

**Custom policies.** `--policy module.path:attr` loads any callable `fn(env, obs) -> commands` with the same interface as the [baselines](Policies-and-Evaluation.md#writing-and-evaluating-a-policy): one command (0 = ACTIVE, 1..3 = SM1..SM3) per controllable sector, so an array of length `env.S`. A class is instantiated with no arguments first. The dropdown name is the object's `name` attribute, or `attr` if it has none. The module must be importable, so run from the project root or install your package.

```python
# my_pkg/my_mod.py
import numpy as np

class MyPolicy:
    name = "night SM3"

    def __call__(self, env, obs=None):
        hour = (env.sim.t / 3600) % 24
        return np.full(env.S, 3 if 1 <= hour < 5 else 0)
```

To view a trained RL agent, wrap it the same way: load the checkpoint in `__init__`, and in `__call__` compute the action from `obs` and map it to commands with `env.action_levels[action]`.

## HTTP API

The page talks to the server through a small JSON API. You can call it directly, for example to script a session or to build another front end. All state lives in one server-side session, guarded by a lock.

| Method | Path | Body / query | Returns |
|---|---|---|---|
| GET | `/api/static` | | Everything fixed for the scenario: area, projection, sites, sectors, tiers, POIs, height raster and coverage (base64), placement curve, policy names, slicing setup. Cached. |
| GET | `/api/state` | | Current episode, time, policy, KPIs, per-sector and per-UE arrays. |
| GET | `/api/footprints` | | Source building polygons in the local frame, with heights. |
| GET | `/api/ue` | `?id=U` | Inspector data for UE `U`. |
| GET | `/api/site` | `?id=I` | Inspector data for site `I`, with its packed viewshed. |
| GET | `/api/los_check` | `?id=I&n=3000` | Viewshed vs ray-trace comparison for site `I`. |
| POST | `/api/step` | `{"n": 10}` | Steps taken (`rows`, one per step) plus the new state. |
| POST | `/api/reset` | `{"seed": 1, "start_hour": 3.0}` | New episode state. |
| POST | `/api/policy` | `{"name": "manual"}` | Selected policy. |
| POST | `/api/command` | `{"sectors": [12, 13], "level": 2}` | Manual command vector (switches to `manual`). |

Errors return HTTP 400 (bad input) or 500 with `{"error": "..."}`, which the page shows as a banner.

```bash
curl -s -X POST localhost:8765/api/step -d '{"n": 60}' | python -c 'import json,sys; print(json.load(sys.stdin)["kpi"]["power_total_w"])'
```

## Embedding in Python

`VizSession` wraps an existing environment, so you can serve a scenario you built yourself:

```python
from oran_asm_sim import ORanASMEnv
from oran_asm_sim.gui.server import VizSession, serve

env = ORanASMEnv({"env": {"seed": 0, "n_ues": 300}})
session = VizSession(env, extra_policies={"mine": MyPolicy()}, seed=0, start_hour=12.0)
serve(session, port=8765, open_browser=True)      # blocks until Ctrl+C
```

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `could not build the scenario` with two extents printed | The study bbox does not overlap the building file. Pass `--fit-bbox` or a `--bbox` inside the file's extent. |
| `Address already in use` | Another GUI is running on that port. Stop it or pass `--port`. |
| Slow start | First build of new geometry (about 10 s), or a long warm-up. Use `--warmup 5` or a smaller preset. |
| Footprints offset from the raster | Wrong coordinate order or projection in the source file; the simulator expects WGS-84 longitude, latitude. |
| Buildings too flat or too tall | Set `geometry.building_height_field` and `building_height_scale` (for example `0.3048` for feet). |
| `policy ... returned N commands, expected M` | A custom policy must return one command per controllable sector (`env.S`), not one per sector. |
| No viewshed / coverage layers | The scenario has no building raster (`los_model="stochastic"` or no geometry). |
