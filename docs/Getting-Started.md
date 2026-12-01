# Getting started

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
