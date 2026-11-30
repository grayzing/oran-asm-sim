import json
import threading
import urllib.request

import numpy as np
import pytest

from oran_asm_sim import ORanASMEnv
from oran_asm_sim.gui.server import VizSession, buildings_bbox, make_handler

SMALL = {"geometry": {"layout": "rings", "n_rings": 1}, "env": {"warmup_s": 2, "n_mini": 5, "seed": 0}}


def _strict_json(obj):
    """Round-trip as the browser would: NaN / Infinity are not valid JSON."""
    return json.loads(json.dumps(obj, allow_nan=False))


@pytest.fixture(scope="module")
def session():
    return VizSession(ORanASMEnv(SMALL), seed=0, start_hour=12.0)


def test_static_payload(session):
    st = _strict_json(session.static())
    sim = session.sim
    assert st["n_sectors"] == sim.S and st["n_ues"] == sim.U and len(st["sites"]["x"]) == sim.dep.n_sites
    r = st["raster"]
    import base64
    h = np.frombuffer(base64.b64decode(r["h_b64"]), np.uint8).reshape(r["nr"], r["nc"])
    assert np.array_equal(h > 0, ~sim.dep.buildings.outdoor)          # quantisation keeps every building
    cov = st["coverage"]
    assert len(cov) == sim.dep.n_tiers
    total = sum(np.frombuffer(base64.b64decode(c["b64"]), np.uint8).astype(int) for c in cov)
    assert np.array_equal(total, sim.dep.site_vis.sum(0))


def test_state_step_and_manual_commands(session):
    session.reset(seed=1, start_hour=12.0)
    s = _strict_json(session.state())
    assert s["step"] == 0 and len(s["ues"]["x"]) == session.sim.U
    assert sum(s["sectors"]["n_ue"]) == int((session.sim.serving >= 0).sum())
    ctrl = session.sim.ctrl[:3]
    macro = np.where(~session.sim.controllable)[0][:1]
    session.set_commands(list(ctrl) + list(macro), 2)                 # macro is silently kept on
    assert session.policy_name == "manual"
    out = _strict_json(session.step(2))
    assert out["step"] == 2 and len(out["rows"]) == 2
    assert all(out["sectors"]["cmd"][c] == 2 for c in ctrl)
    assert out["sectors"]["cmd"][int(macro[0])] == 0
    assert all(out["sectors"]["state"][c] == 2 for c in ctrl)        # asleep
    assert all(out["sectors"]["n_ue"][c] == 0 for c in ctrl)         # UEs handed off
    with pytest.raises(ValueError):
        session.set_commands([int(ctrl[0])], 9)
    with pytest.raises(KeyError):
        session.set_policy("nope")


def test_ue_and_site_detail(session):
    sim = session.sim
    u = int(np.where(sim.serving >= 0)[0][0])
    d = _strict_json(session.ue_detail(u))
    assert d["serving"] == int(sim.serving[u])
    assert any(c["sector"] == d["serving"] for c in d["candidates"])
    site = int(sim.dep.sector_site[sim.ctrl[0]])
    sd = _strict_json(session.site_detail(site))
    import base64
    bits = np.unpackbits(np.frombuffer(base64.b64decode(sd["vis_b64"]), np.uint8),
                         bitorder="little")[:sim.dep.site_vis.shape[1]].astype(bool)
    assert np.array_equal(bits, sim.dep.site_vis[site])


def test_los_check(session):
    site = int(np.argmax(session.sim.dep.site_vis.sum(1)))            # a site that sees something
    r = _strict_json(session.los_check(site, n=400))
    assert r["n"] > 0 and 0.9 <= r["agree_frac"] <= 1.0
    assert r["vis_only"] + r["ray_only"] == len(r["mismatches"]["x"])


def test_footprints_and_bbox(session):
    fp = _strict_json(session.footprints())
    assert fp["polys"] and len(fp["polys"]) == len(fp["heights"])
    s, w, n, e = buildings_bbox(fp["path"])
    assert s < n and w < e


def test_http_roundtrip(session):
    from http.server import ThreadingHTTPServer
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(session))
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        assert b"<canvas" in urllib.request.urlopen(base + "/").read()
        req = urllib.request.Request(base + "/api/step", json.dumps({"n": 1}).encode(),
                                     {"Content-Type": "application/json"})
        assert "rows" in json.load(urllib.request.urlopen(req))
        req = urllib.request.Request(base + "/api/policy", json.dumps({"name": "nope"}).encode())
        with pytest.raises(urllib.error.HTTPError) as ei:
            urllib.request.urlopen(req)
        assert ei.value.code == 400
    finally:
        httpd.shutdown()
        httpd.server_close()
