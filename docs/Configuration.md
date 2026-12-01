# Configuration

## Configuring a scenario

All configuration lives in nested dataclasses in [oran_asm_sim/config.py](../oran_asm_sim/config.py):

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

## Using your own study area and buildings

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

## Presets and speed

Timings are from a 2-core cloud VM with numpy 2, running a single process.

| Preset | Layout | Sites / sectors / UEs | ms per 1 s step (night / busy hour) |
|---|---|---|---|
| `dtla_full` (default) | 8 macros + 44 viewshed-placed mmWave sites | 52 / 156 / 1560 | ~70 / ~150 |
| `dtla_hex` | 8 macros + hex fill, geometric LOS | 53 / 159 / 1590 | ~75 / ~130 |
| `dtla_19site` | 3 macros + 19-site rings | 22 / 66 / 660 | ~30 / ~65 |
| `fast` | 7-site rings (macro + 6), 5 mini-periods, 300-step episodes | 7 / 21 / 210 | ~8 / ~20 |

MIMO fading and CQI are only computed for UEs with data, so cost scales with the number of backlogged UEs. RLlib parallelises across env runners.
