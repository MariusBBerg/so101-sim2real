import mujoco
import numpy as np
import pytest

import config
from experiments.throw import f3_throw_real
from experiments.throw.f3_plan import forecast_from_edge, load_forecast, screen_session
from experiments.throw.f3_score import score
from sim.arm import MODEL_PATH, sim_angles_to_counts


def test_forecast_is_the_frozen_one_and_in_the_ruler_frame():
    x, y = forecast_from_edge(load_forecast())
    assert x == pytest.approx(25.6, abs=0.05)
    assert y == pytest.approx(0.3, abs=0.05)


def test_edge_offset_matches_the_base_mesh():
    m = mujoco.MjModel.from_xml_path(str(MODEL_PATH))
    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    front = -np.inf
    for g in range(m.ngeom):
        if m.body(m.geom_bodyid[g]).name == "base" and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = m.geom_dataid[g]
            p = m.mesh_vert[m.mesh_vertadr[mesh]:m.mesh_vertadr[mesh] + m.mesh_vertnum[mesh]]
            front = max(front, (p @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])[:, 0].max())
    assert front == pytest.approx(config.THROW_F3_EDGE_X, abs=0.002)


def test_screen_passes_when_held_high_and_refuses_the_ready_pose():
    forecast = load_forecast()
    high = {**forecast["start"], 5: 2048, 6: 2100}
    table, tray, problems = screen_session(high, forecast)
    assert problems == [] and table > 0.2
    ready = sim_angles_to_counts(np.radians([0, -65, 55, 60, 0, -10]))
    _, tray, problems = screen_session(ready, forecast)
    assert tray < config.THROW_F3_TRAY_RIM_M + config.MIN_CLEARANCE_M
    assert any("over the tray" in p for p in problems)


def test_score_rule():
    f = (25.6, 0.3)
    good = [(25.0 + 0.1 * k, 0.5) for k in range(8)] + [None, None]
    assert score(good, f)["passes"]
    assert not score(good[:7] + [None] * 3, f)["passes"]            # only 7 land
    far = [(30.0, 0.0)] * 10
    assert not score(far, f)["passes"]                                # 4.4 cm off


class FakeBus:
    def __init__(self):
        self.writes = []

    def write(self, motor, address, data):
        self.writes.append((f3_throw_real.time.monotonic(), motor, int.from_bytes(data, "little")))

    def read(self, motor, address, size):
        return bytes(size)


def test_throw_writes_open_first_then_the_step(monkeypatch):
    monkeypatch.setattr(config, "THROW_F3_LOG_AFTER_S", 0.05)
    forecast = load_forecast()
    bus = FakeBus()
    log = f3_throw_real.throw(bus, forecast["goal"], forecast["throw"]["t_open"], 3200)
    phases = [(w["phase"], w["motor"]) for w in log["goal_writes"]]
    assert phases == [("open", 6), ("step", 2), ("step", 3), ("step", 4)]
    t_open = log["goal_writes"][0]["t"]
    t_step = log["goal_writes"][1]["t"]
    assert t_step - t_open == pytest.approx(0.069, abs=0.003)
    assert [v for _, _, v in bus.writes] == [3200] + [forecast["goal"][m] for m in (2, 3, 4)]


def test_landing_input(monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: "25.5, -0.5")
    assert f3_throw_real.ask_landing() == ({"text": "25.5, -0.5", "x_cm": 25.5, "y_cm": -0.5}, True)
    monkeypatch.setattr("builtins.input", lambda _: "bounced out")
    assert f3_throw_real.ask_landing()[0]["x_cm"] is None
