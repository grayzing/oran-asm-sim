"""Browser-based visualiser for :class:`ORanASMEnv` (stdlib HTTP server + canvas UI).

Lets you check the imported geometry (building raster vs. source footprints),
the per-site voxel viewsheds (incl. a brute-force ray-trace spot check), the
UE <-> sector associations, per-sector traffic load and cell states, and step the
simulation manually under a baseline, random, manual or user-supplied policy.

    python -m oran_asm_sim.gui                                   # default DTLA scenario
    python -m oran_asm_sim.gui --preset fast --hour 18
    python -m oran_asm_sim.gui --buildings data/ucr_buildings.geojson --fit-bbox
    python -m oran_asm_sim.gui --config my_cfg.json --set env.n_ues=500
    python -m oran_asm_sim.gui --policy my_pkg.my_mod:my_policy

A custom policy is ``fn(env, obs) -> commands`` with one sleep level (0..3) per
controllable sector (``env.S`` entries), like :mod:`oran_asm_sim.baselines`; a class
is instantiated with no arguments first.

Only numpy (plus the simulator's own deps) is needed; the UI runs in any browser.
The server binds to 127.0.0.1 by default.
"""
from __future__ import annotations

import argparse
import base64
import importlib
import json
import os
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable, Dict, Optional
from urllib.parse import parse_qs, urlparse

import numpy as np

from ..baselines import AlwaysOn, FixedASM, LoadThresholdSleep
from ..config import PRESETS, SimConfig
from ..env import ORanASMEnv
from ..geometry import _iter_polygons, _load_geojson, _parse_height
from ..simulator import STATE_NAMES

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
HISTORY_KEYS = ("time_s", "hour", "reward", "power_total_w", "power_ctrl_w", "power_fixed_w", "power_norm",
                "offered_bps", "served_bps", "qos_violation_frac", "outage_frac", "drop_frac", "blocked_frac",
                "sleep_frac", "handovers", "ho_forced", "rlf", "ue_tput_mean_bps", "ue_tput_p5_bps",
                "backlog_bits", "urllc_latency_mean_s", "urllc_latency_p99_s", "urllc_latency_max_s",
                "urllc_latency_viol_frac", "urllc_pkts_delivered", "mmtc_connected", "mmtc_devices")


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode("ascii")


def _lst(a, nd: Optional[int] = None):
    a = np.nan_to_num(np.asarray(a, float), nan=0.0, posinf=1e30, neginf=-1e30)
    return (np.round(a, nd) if nd is not None else a).tolist()


def _num(v):
    if isinstance(v, (np.integer, int)):
        return int(v)
    if isinstance(v, (np.floating, float)):
        v = float(v)
        return v if np.isfinite(v) else None
    return v


class RandomPolicy:
    name = "random"

    def __call__(self, env, obs=None):
        return env.action_levels[env.action_space.sample()]


class ManualPolicy:
    """Holds a per-sector command vector (all sectors) edited from the UI."""
    name = "manual"

    def __init__(self, n_sectors: int):
        self.cmd = np.zeros(n_sectors, int)

    def __call__(self, env, obs=None):
        return self.cmd[env.ctrl]


def load_policy(spec: str):
    """``module.path:attr`` -> policy callable (classes are instantiated)."""
    mod, _, attr = spec.partition(":")
    if not attr:
        raise ValueError(f"policy spec must be module:attr, got {spec!r}")
    obj = getattr(importlib.import_module(mod), attr)
    if isinstance(obj, type):
        obj = obj()
    if not getattr(obj, "name", None):
        try:
            obj.name = attr
        except AttributeError:
            pass
    return obj


# --------------------------------------------------------------------------- #
class VizSession:
    """Owns the env and turns its state into JSON-able dicts. All public methods
    take the session lock, so the HTTP handler threads can call them directly."""

    def __init__(self, env: ORanASMEnv, extra_policies: Optional[Dict[str, Callable]] = None,
                 seed: Optional[int] = 0, start_hour: Optional[float] = None):
        self.env = env
        self.sim = env.sim
        self.lock = threading.RLock()
        self.manual = ManualPolicy(self.sim.S)
        pols = [AlwaysOn(), FixedASM(1), FixedASM(2), FixedASM(3), LoadThresholdSleep(), RandomPolicy(),
                self.manual]
        self.policies: Dict[str, Callable] = {p.name: p for p in pols}
        for name, p in (extra_policies or {}).items():
            self.policies[name] = p
        self.policy_name = next(iter(extra_policies)) if extra_policies else "always-on"
        self.episode = 0
        self.seed = seed
        self.start_hour = start_hour if start_hour is not None else env.cfg.env.start_hour
        self._static = None
        self._footprints = None
        self.reset(seed, self.start_hour)

    # ------------------------------------------------------------------ #
    def reset(self, seed=None, start_hour=None):
        with self.lock:
            if seed is not None:
                self.seed = int(seed)
            if start_hour is not None:
                self.start_hour = float(start_hour)
            t0 = time.time()
            self.obs, self.info = self.env.reset(seed=self.seed, options={"start_hour": self.start_hour})
            self.reward = None
            self.episode += 1
            self.done = False
            return {"reset_s": time.time() - t0, **self.state()}

    def set_policy(self, name: str):
        with self.lock:
            if name not in self.policies:
                raise KeyError(f"unknown policy {name!r}")
            if name == "manual" and self.policy_name != "manual":
                self.manual.cmd = self.sim.last_actions.copy()
            self.policy_name = name
            return {"policy": name}

    def set_commands(self, sectors, level: int):
        with self.lock:
            level = int(level)
            if level not in set(int(x) for x in self.env.action_levels):
                raise ValueError(f"level {level} not in env.action_set {[int(x) for x in self.env.action_levels]}")
            if self.policy_name != "manual":
                self.manual.cmd = self.sim.last_actions.copy()
                self.policy_name = "manual"
            s = np.asarray(sectors, int)
            s = s[self.sim.controllable[s]]
            self.manual.cmd[s] = level
            return {"policy": self.policy_name, "manual_cmd": self.manual.cmd.tolist()}

    def step(self, n: int = 1):
        with self.lock:
            env, rows = self.env, []
            lv = [int(x) for x in env.action_levels]
            t0 = time.time()
            for _ in range(max(1, int(n))):
                cmd = np.asarray(self.policies[self.policy_name](env, self.obs), int).reshape(-1)
                if cmd.shape[0] != env.S:
                    raise ValueError(f"policy {self.policy_name!r} returned {cmd.shape[0]} commands, "
                                     f"expected {env.S} (one per controllable sector)")
                a_idx = np.array([lv.index(int(x)) if int(x) in lv else 0 for x in cmd])
                self.obs, self.reward, term, trunc, self.info = env.step(a_idx)
                rows.append(self._history_row())
                if term or trunc:
                    self.done = True
                    break
            return {"step_s": time.time() - t0, "rows": rows, **self.state()}

    def _history_row(self):
        m = self.sim.last
        row = {k: _num(m[k]) for k in HISTORY_KEYS if k in m}
        row["reward"] = _num(self.reward)
        row["step"] = self.sim.step_count
        return row

    # ------------------------------------------------------------------ #
    def static(self):
        """Everything that does not change during an episode (cached)."""
        with self.lock:
            if self._static is None:
                self._static = self._build_static()
            return self._static

    def _build_static(self):
        sim, dep, cfg = self.sim, self.sim.dep, self.env.cfg
        out = dict(
            area_min=_lst(dep.area_min, 2), area_max=_lst(dep.area_max, 2),
            polygon=None if dep.area_polygon_xy is None else _lst(dep.area_polygon_xy, 1),
            proj=dict(lat0=dep.proj.lat0, lon0=dep.proj.lon0, kx=float(dep.proj._kx), ky=float(dep.proj._ky)),
            tier_names=list(dep.tier_names),
            sites=dict(x=_lst(dep.site_xy[:, 0], 1), y=_lst(dep.site_xy[:, 1], 1),
                       h=_lst(dep.site_h if dep.site_h is not None else np.zeros(dep.n_sites), 1),
                       tilt=_lst(dep.site_tilt_deg if dep.site_tilt_deg is not None else np.zeros(dep.n_sites), 1),
                       tier=np.asarray(dep.site_tier, int).tolist()),
            sectors=dict(site=np.asarray(dep.sector_site, int).tolist(), az=_lst(dep.sector_az_deg, 1),
                         tier=np.asarray(dep.sector_tier, int).tolist(),
                         ctrl=sim.controllable.astype(int).tolist(),
                         p_full=_lst(sim.power.p_full, 1)),
            pois=[dict(name=n, x=float(x), y=float(y)) for (x, y), n in zip(dep.poi_xy, dep.poi_names)],
            n_ues=int(sim.U), n_sectors=int(sim.S), n_sites=int(dep.n_sites),
            buildings_source=dep.buildings_source,
            buildings_path=dep.buildings_path,
            layout=cfg.geometry.layout, los_model=cfg.radio.los_model,
            action_levels=[int(x) for x in self.env.action_levels],
            state_names=list(STATE_NAMES),
            policies=list(self.policies),
            decision_interval_s=cfg.env.decision_interval_s, episode_steps=cfg.env.episode_steps,
            h_ut=cfg.radio.h_ut_m, rsrp_min_dbm=cfg.radio.rsrp_min_dbm,
            ho_hysteresis_db=cfg.radio.ho_hysteresis_db,
            rsrp_offset_db=_lst(np.array([t.rsrp_offset_db for t in sim.tiers]), 1),
            raster=None, coverage=None, placement=None,
            slicing=dict(enabled=bool(sim.slicing_enabled), names=list(sim.slice_names),
                         prbs_per_tier=sim.slice_prbs.tolist(),
                         n_ue=np.bincount(sim.ue_slice, minlength=sim.K).tolist(),
                         urllc_latency_budget_s=cfg.slicing.urllc_latency_budget_s),
        )
        b = dep.buildings
        if b is not None:
            hmax = float(max(b.h.max(), 1.0))
            q = np.clip(np.round(b.h / hmax * 255.0), 0, 255).astype(np.uint8)
            q[(b.h > 0) & (q == 0)] = 1                                  # keep tiny buildings visible
            out["raster"] = dict(origin=_lst(b.origin, 3), res=b.res, nr=int(b.shape[0]), nc=int(b.shape[1]),
                                 hmax=hmax, n_buildings=int(b.n_buildings), h_b64=_b64(q),
                                 outdoor_frac=float(b.outdoor.mean()))
            if dep.site_vis is not None:
                cov = []
                for t in range(dep.n_tiers):
                    m = np.asarray(dep.site_tier) == t
                    cnt = dep.site_vis[m].sum(0, dtype=np.int32) if m.any() else np.zeros(b.h.size, np.int32)
                    cov.append(dict(tier=t, name=dep.tier_names[t], max=int(cnt.max()),
                                    seen_frac=float((cnt[b.outdoor.reshape(-1)] > 0).mean()),
                                    b64=_b64(np.minimum(cnt, 255).astype(np.uint8))))
                out["coverage"] = cov
        pl = dep.placement
        if pl is not None:
            out["placement"] = dict(n_candidates=int(pl.n_candidates), n_sa_cells=int(pl.n_sa_cells),
                                    curve=_lst(pl.coverage_curve, 4))
        return out

    def footprints(self):
        """Source building polygons projected to the local frame (to compare with the raster)."""
        with self.lock:
            if self._footprints is not None:
                return self._footprints
            dep, geo = self.sim.dep, self.env.cfg.geometry
            path = dep.buildings_path
            if not path or not os.path.exists(path):
                self._footprints = {"path": path, "polys": [], "heights": []}
                return self._footprints
            lo, hi = dep.area_min, dep.area_max
            polys, hs = [], []
            for ring, props in _iter_polygons(_load_geojson(path)):
                xy = dep.proj.to_xy(ring[:, 1], ring[:, 0]).reshape(-1, 2)
                if np.any(xy.max(0) < lo) or np.any(xy.min(0) > hi):
                    continue
                polys.append(np.round(xy, 1).reshape(-1).tolist())
                hs.append(round(_parse_height(props, geo.building_default_height_m, geo.building_height_scale,
                                              geo.building_height_field), 1))
            self._footprints = {"path": path, "polys": polys, "heights": hs}
            return self._footprints

    # ------------------------------------------------------------------ #
    def state(self):
        with self.lock:
            sim, m, S, U = self.sim, self.sim.last, self.sim.S, self.sim.U
            zS, zU = np.zeros(S), np.zeros(U)
            serv = sim.serving
            cov = serv >= 0
            ue_off = m.get("ue_offered_bps", zU)
            ue_srv = m.get("ue_served_bps", zU)
            indoor = getattr(sim, "_indoor", sim.mob.indoor)
            los_srv = np.zeros(U, bool)
            if hasattr(sim.chan, "los_sector"):
                los_srv[cov] = sim.chan.los_sector[np.where(cov)[0], serv[cov]]
            flags = (indoor.astype(int) | (los_srv.astype(int) << 1) | (sim.mob.in_car.astype(int) << 2)
                     | ((sim.backlog > 0).astype(int) << 3))
            xy = sim.mob.xy
            kpi = {k: _num(v) for k, v in m.items() if np.isscalar(v)}
            kpi["reward"] = _num(self.reward)
            return dict(
                episode=self.episode, step=sim.step_count, t=float(sim.t), hour=float((sim.t / 3600) % 24),
                period=sim.mob.period, done=self.done, policy=self.policy_name, seed=self.seed,
                start_hour=self.start_hour,
                manual_cmd=self.manual.cmd.tolist(), kpi=kpi,
                sectors=dict(
                    state=sim.state.tolist(), level=sim.sleep_level.tolist(), cmd=sim.last_actions.tolist(),
                    util=_lst(m.get("util_sector", zS), 3), n_ue=np.bincount(serv[cov], minlength=S).tolist(),
                    offered=_lst(np.bincount(serv[cov], weights=ue_off[cov], minlength=S), 0),
                    served=_lst(m.get("served_sector_bps", zS), 0),
                    backlog=_lst(sim.sector_backlog(), 0),
                    power=_lst(m.get("power_sector_w", zS), 1),
                    sleep_frac=_lst(m.get("sleep_frac_sector", zS), 3),
                    sinr=_lst(sim.sector_mean_sinr_db(), 1),
                    ho_in=np.asarray(m.get("ho_in_sector", np.zeros(S, int)), int).tolist(),
                    ho_out=np.asarray(m.get("ho_out_sector", np.zeros(S, int)), int).tolist(),
                ),
                ues=dict(x=_lst(xy[:, 0], 1), y=_lst(xy[:, 1], 1), serving=serv.tolist(), flags=flags.tolist(),
                         offered=_lst(ue_off, 0), served=_lst(ue_srv, 0), backlog=_lst(sim.backlog, 0),
                         sinr=_lst(sim.wb_sinr_db, 1), slice=sim.ue_slice.tolist()),
            )

    # ------------------------------------------------------------------ #
    def ue_detail(self, u: int, k: int = 8):
        """Why UE ``u`` is attached where it is: the best sectors by the cell-selection metric."""
        with self.lock:
            sim, dep = self.sim, self.sim.dep
            u = int(u)
            if not 0 <= u < sim.U:
                raise ValueError("bad UE index")
            xy = sim.mob.xy[u]
            out = dict(ue=u, x=float(xy[0]), y=float(xy[1]), serving=int(sim.serving[u]),
                       slice=sim.slice_names[int(sim.ue_slice[u])],
                       prev_serving=int(sim.prev_serving[u]), handovers=int(sim.ue_handovers[u]),
                       indoor=bool(getattr(sim, "_indoor", sim.mob.indoor)[u]),
                       in_car=bool(sim.mob.in_car[u]), vehicle=bool(sim.mob.is_vehicle[u]),
                       backlog_bits=float(sim.backlog[u]), sinr_db=float(sim.wb_sinr_db[u]),
                       offered_bps=float(sim.last.get("ue_offered_bps", np.zeros(sim.U))[u]),
                       served_bps=float(sim.last.get("ue_served_bps", np.zeros(sim.U))[u]),
                       candidates=[], los_cell=None)
            b = dep.buildings
            if b is not None:
                f = int(b.outdoor_flat_index(xy[None])[0])
                r, c = divmod(f, b.shape[1])
                out["los_cell"] = dict(x=float(b.origin[0] + (c + 0.5) * b.res),
                                       y=float(b.origin[1] + (r + 0.5) * b.res),
                                       height_here=float(b.height_at(xy[None])[0]),
                                       d_in=float(b.indoor_distance(xy[None])[0]))
            if sim.G is None:
                return out
            rsrp = 10 * np.log10(np.maximum(sim.G[u] / 12.0, 1e-30)) + 30
            metric = sim._selection_metric(sim.G[u:u + 1], sim.on_air)[0]
            order = np.argsort(-(rsrp + sim.rsrp_offset))[:k]
            if out["serving"] >= 0 and out["serving"] not in order:
                order = np.append(order, out["serving"])
            sinr = sim.sinr_toward(np.full(order.size, u), order)
            site = dep.sector_site
            for s, q in zip(order, sinr):
                out["candidates"].append(dict(
                    sector=int(s), site=int(site[s]), tier=int(sim.sector_tier[s]), rsrp_dbm=float(rsrp[s]),
                    metric=_num(metric[s]), on_air=bool(sim.on_air[s]), los=bool(sim.chan.los[u, site[s]]),
                    d2d_m=float(sim.chan.d2d_site[u, site[s]]), sinr_db=float(q)))
            return out

    def site_detail(self, i: int):
        with self.lock:
            sim, dep = self.sim, self.sim.dep
            i = int(i)
            if not 0 <= i < dep.n_sites:
                raise ValueError("bad site index")
            out = dict(site=i, x=float(dep.site_xy[i, 0]), y=float(dep.site_xy[i, 1]),
                       h=float(dep.site_h[i]) if dep.site_h is not None else None,
                       tier=int(dep.site_tier[i]), sectors=np.where(dep.sector_site == i)[0].tolist(),
                       vis_b64=None, n_vis=0, roof_h=None)
            b = dep.buildings
            if b is not None:
                out["roof_h"] = float(b.height_at(dep.site_xy[i:i + 1])[0])
            if dep.site_vis is not None:
                v = dep.site_vis[i]
                out["vis_b64"] = _b64(np.packbits(v.astype(np.uint8), bitorder="little"))
                out["n_vis"] = int(v.sum())
                out["vis_frac"] = float(v.sum() / max(b.outdoor.sum(), 1))
            return out

    def los_check(self, i: int, n: int = 3000, seed: int = 0):
        """Compare site ``i``'s cached viewshed with brute-force ray tracing on random outdoor
        cells within the viewshed radius. Returns agreement and the mismatching cells."""
        with self.lock:
            sim, dep, cfg = self.sim, self.sim.dep, self.env.cfg
            b = dep.buildings
            if b is None or dep.site_vis is None:
                raise ValueError("no building raster / viewsheds in this scenario")
            i = int(i)
            radius = cfg.geometry.viewshed_radius_m if dep.site_tier[i] == dep.n_tiers - 1 and \
                dep.placement is not None else max(cfg.geometry.viewshed_radius_m, 1500.0)
            ctr = b.cell_centers().reshape(-1, 2)
            d = np.hypot(*(ctr - dep.site_xy[i]).T)
            cand = np.where(b.outdoor.reshape(-1) & (d <= radius) & (d > b.res))[0]
            rng = np.random.default_rng(seed)
            pick = rng.choice(cand, min(int(n), cand.size), replace=False) if cand.size else cand
            vis = dep.site_vis[i, pick]
            n_samples = int(np.ceil(radius / (0.5 * b.res)))
            ray = np.zeros(pick.size, bool)
            for j in range(0, pick.size, 500):                       # bounded memory
                sl = slice(j, j + 500)
                ray[sl] = b.los_raytrace(ctr[pick[sl]], dep.site_xy[i:i + 1], cfg.radio.h_ut_m,
                                         dep.site_h[i:i + 1], n_samples)[:, 0]
            mis = vis != ray
            return dict(site=i, n=int(pick.size), radius_m=float(radius),
                        agree_frac=float(1 - mis.mean()) if pick.size else None,
                        los_vis=int(vis.sum()), los_ray=int(ray.sum()),
                        vis_only=int((vis & ~ray).sum()), ray_only=int((~vis & ray).sum()),
                        mismatches=dict(x=_lst(ctr[pick[mis], 0], 1), y=_lst(ctr[pick[mis], 1], 1),
                                        vis=vis[mis].astype(int).tolist()))


# --------------------------------------------------------------------------- #
def make_handler(session: VizSession):
    class Handler(BaseHTTPRequestHandler):
        server_version = "oran-asm-viz/1"

        def log_message(self, fmt, *args):            # quiet
            pass

        def _send(self, code, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj, code=HTTPStatus.OK):
            self._send(code, json.dumps(obj, separators=(",", ":")).encode(), "application/json")

        def _dispatch(self, fn):
            try:
                self._json(fn())
            except (KeyError, ValueError, IndexError) as e:
                msg = e.args[0] if isinstance(e, KeyError) and e.args else str(e)
                self._json({"error": f"{type(e).__name__}: {msg}"}, HTTPStatus.BAD_REQUEST)
            except Exception as e:                    # pragma: no cover - surfaced in the UI
                import traceback
                traceback.print_exc()
                self._json({"error": f"{type(e).__name__}: {e}"}, HTTPStatus.INTERNAL_SERVER_ERROR)

        def do_GET(self):
            url = urlparse(self.path)
            q = {k: v[-1] for k, v in parse_qs(url.query).items()}
            p = url.path
            if p in ("/", "/index.html"):
                with open(os.path.join(STATIC_DIR, "index.html"), "rb") as f:
                    return self._send(HTTPStatus.OK, f.read(), "text/html; charset=utf-8")
            routes = {
                "/api/static": session.static,
                "/api/state": session.state,
                "/api/footprints": session.footprints,
                "/api/ue": lambda: session.ue_detail(int(q["id"])),
                "/api/site": lambda: session.site_detail(int(q["id"])),
                "/api/los_check": lambda: session.los_check(int(q["id"]), int(q.get("n", 3000))),
            }
            if p in routes:
                return self._dispatch(routes[p])
            self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            try:
                body = json.loads(self.rfile.read(n) or b"{}")
            except json.JSONDecodeError:
                return self._json({"error": "bad JSON"}, HTTPStatus.BAD_REQUEST)
            p = urlparse(self.path).path
            routes = {
                "/api/step": lambda: session.step(int(body.get("n", 1))),
                "/api/reset": lambda: session.reset(body.get("seed"), body.get("start_hour")),
                "/api/policy": lambda: session.set_policy(body["name"]),
                "/api/command": lambda: session.set_commands(body["sectors"], body["level"]),
            }
            if p in routes:
                return self._dispatch(routes[p])
            self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")

    return Handler


def serve(session: VizSession, host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True):
    httpd = ThreadingHTTPServer((host, port), make_handler(session))
    url = f"http://{host}:{httpd.server_address[1]}/"
    print(f"[viz] serving on {url}  (Ctrl+C to stop)", flush=True)
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[viz] stopped")
    finally:
        httpd.server_close()


# --------------------------------------------------------------------------- #
def _parse_value(v: str):
    try:
        return json.loads(v)
    except json.JSONDecodeError:
        return v


def buildings_bbox(path: str, pad_deg: float = 0.0):
    """(S, W, N, E) extent of all polygons in a building file."""
    rings = [r for r, _ in _iter_polygons(_load_geojson(path))]
    if not rings:
        raise SystemExit(f"no polygons in {path}")
    a = np.concatenate(rings)
    return (round(float(a[:, 1].min()) - pad_deg, 6), round(float(a[:, 0].min()) - pad_deg, 6),
            round(float(a[:, 1].max()) + pad_deg, 6), round(float(a[:, 0].max()) + pad_deg, 6))


def build_config(args) -> dict:
    cfg: Dict[str, dict] = {k: dict(v) for k, v in PRESETS[args.preset].items()}
    if args.config:
        with open(args.config) as f:
            for sec, kv in json.load(f).items():
                if isinstance(kv, dict):
                    cfg.setdefault(sec, {}).update(kv)
                else:
                    cfg[sec] = kv
    if args.buildings:
        cfg.setdefault("geometry", {})["buildings_geojson"] = args.buildings
    if args.bbox:
        cfg.setdefault("geometry", {})["bbox"] = tuple(args.bbox)
    elif args.fit_bbox:
        path = cfg.get("geometry", {}).get("buildings_geojson")
        if not path:
            raise SystemExit("--fit-bbox needs a building file (--buildings or geometry.buildings_geojson)")
        cfg["geometry"]["bbox"] = buildings_bbox(path)
        print(f"[viz] study bbox from {path}: {cfg['geometry']['bbox']}", flush=True)
    if args.warmup is not None:
        cfg.setdefault("env", {})["warmup_s"] = args.warmup
    for item in args.set or []:
        key, _, val = item.partition("=")
        sec, _, rest = key.partition(".")
        if not rest:
            raise SystemExit(f"--set expects section.key=value, got {item!r}")
        cfg.setdefault(sec, {})[rest] = _parse_value(val)
    cfg.setdefault("env", {})["seed"] = args.seed
    return cfg


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m oran_asm_sim.gui", description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", default="dtla_full", choices=list(PRESETS))
    ap.add_argument("--config", help="JSON file with a (partial) SimConfig dict, merged over the preset")
    ap.add_argument("--buildings", help="building GeoJSON / Overpass JSON (geometry.buildings_geojson)")
    ap.add_argument("--bbox", nargs=4, type=float, metavar=("S", "W", "N", "E"),
                    help="study area in WGS-84 degrees (geometry.bbox); must lie inside the building file")
    ap.add_argument("--fit-bbox", action="store_true", help="use the building file's extent as the study area")
    ap.add_argument("--set", action="append", metavar="SEC.KEY=VALUE",
                    help="extra config override, e.g. --set env.n_ues=500 --set geometry.layout=rings")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hour", type=float, default=None, help="start hour of day (default: env.start_hour)")
    ap.add_argument("--warmup", type=float, default=None, help="override env.warmup_s (always-on warm-up)")
    ap.add_argument("--policy", action="append", metavar="MODULE:ATTR",
                    help="extra policy fn(env, obs) -> per-ctrl-sector levels; repeatable, first is selected")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--no-browser", action="store_true")
    a = ap.parse_args(argv)

    cfg = build_config(a)
    t0 = time.time()
    try:
        env = ORanASMEnv(SimConfig.from_dict(cfg))
    except ValueError as e:
        g = cfg.get("geometry", {})
        hint = ""
        if g.get("buildings_geojson") and "bbox" not in g:
            hint = (f"\n  building file extent (S, W, N, E): {buildings_bbox(g['buildings_geojson'])}"
                    f"\n  study bbox: {SimConfig.from_dict(cfg).geometry.bbox}\n  -> pass --fit-bbox or --bbox S W N E")
        raise SystemExit(f"[viz] could not build the scenario: {e}{hint}")
    extra = {}
    for spec in a.policy or []:
        p = load_policy(spec)
        extra[getattr(p, "name", spec)] = p
    print(f"[viz] built scenario in {time.time() - t0:.1f}s: {env.sim.dep.n_sites} sites, {env.sim.S} sectors, "
          f"{env.sim.U} UEs, buildings: {env.sim.dep.buildings_source}", flush=True)
    t0 = time.time()
    session = VizSession(env, extra, seed=a.seed, start_hour=a.hour)
    print(f"[viz] reset + warm-up in {time.time() - t0:.1f}s", flush=True)
    serve(session, a.host, a.port, not a.no_browser)


if __name__ == "__main__":
    main()
