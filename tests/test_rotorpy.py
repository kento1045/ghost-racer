import json

import pytest
import torch

from sim_env.control_response import action_to_rc
from sim_env.rotorpy_backend import AIR65, BatchedDroneSimulator
from web.drone_manual_sim.web_app import FlightSession


def test_rpyt_and_flu_directions():
    actions = torch.tensor([[-1., -1., -1., -1.], [0.] * 4, [1.] * 4])
    assert action_to_rc(actions).tolist() == [[1000.] * 4, [1500.] * 4, [2000.] * 4]
    sim = BatchedDroneSimulator(num_envs=3)
    actions = torch.eye(3, 4)
    for _ in range(10):
        state = sim.step_action(actions)
    roll, pitch, yaw = state["w"].diag()
    assert roll > 0 and pitch > 0 and yaw < 0
    assert state["v"][0, 1] < 0 and state["v"][1, 0] > 0


@pytest.mark.parametrize("device", ["cpu", "cuda", "mps"])
def test_batch_matches_single_and_resets_independently(device):
    if ((device == "cuda" and not torch.cuda.is_available())
            or (device == "mps" and not torch.backends.mps.is_available())):
        pytest.skip(f"{device} unavailable")
    single = BatchedDroneSimulator()
    batch = BatchedDroneSimulator(num_envs=3, device=device)
    action = torch.tensor([[.2, -.4, .1, 0.], [0., 0., 0., -1.], [0., 0., 0., 1.]], device=device)
    rc = action_to_rc(action[:1].cpu())
    for _ in range(25):
        reference = single.step_rc(rc)
        state = batch.step_action(action)
    for key, value in state.items():
        assert value.device.type == device and value.dtype == torch.float32
        torch.testing.assert_close(value[:1].cpu(), reference[key], rtol=2e-4, atol=2e-5)
    assert state["x"][2, 2] > state["x"][0, 2] > state["x"][1, 2] == 0
    last = state["x"][2].clone()
    batch.reset([0])
    assert batch.steps.tolist() == [0, 25, 25]
    assert state["q"][0].tolist() == [0., 0., 0., 1.]
    assert state["rotor_speeds"][0].count_nonzero() == 0
    torch.testing.assert_close(state["x"][2], last)


def test_upstream_rotorpy_3_reference():
    # Generated with the unmodified RotorPy 3.0.0 wheel, torch default float64,
    # weight = -mass*g, k_w = [50,50,40], noise off, aero on, two 5 ms RK4
    # steps with the provisional cmd_ctbr limiter applied before each step.
    sim = BatchedDroneSimulator()
    sim.reset(x=[0., 0., 1.], q=[.1, .2, .3, .9], v=[1., -2., .5], w=[.4, -.15, .7],
              wind=[.1, .5, -.2], rotor_speeds=[3900., 4000., 4050., 3950.])
    state = sim.step_rc([[1700., 1450., 1800., 1450.]])
    expected = dict(x=[.010216048, -.020004953, 1.004959210],
                    v=[1.04864819, -2.00184956, .50278275],
                    q=[.10646359, .20502194, .30963674, .92236468],
                    w=[1.03345521, -.23129379, .33165573],
                    rotor_speeds=[2507.10932, 7556.38286, 775.30925, 7209.96002])
    for key, values in expected.items():
        torch.testing.assert_close(state[key][0], torch.tensor(values), rtol=1e-5, atol=1e-6)


def test_hover_and_stability():
    sim = BatchedDroneSimulator(num_envs=8)
    p = sim.vehicle.params
    speed = (sim.mass * sim.gravity / (4 * p.k_eta))**.5
    sim.reset(x=[0, 0, 1], rotor_speeds=[speed] * 4)
    hover = [1500.] * 3 + [1000 + 1000 * sim.hover_throttle]
    rc = torch.tensor([hover] + [[2000., 1000., 2000., 2000.]] * 7)
    rng = torch.Generator().manual_seed(7)
    for i in range(300):
        if i % 30 == 0:
            rc[2:].uniform_(1000, 2000, generator=rng)
        state = sim.step_rc(rc)
    assert state["x"][0, 2].item() == pytest.approx(1., abs=1e-4)
    assert all(t.isfinite().all() for t in state.values())
    torch.testing.assert_close(state["q"].norm(dim=-1), torch.ones(8))


def test_manual_session_and_atomic_reload(tmp_path):
    path = tmp_path / "air.json"
    path.write_text(AIR65.read_text())
    session = FlightSession(path, 100.)
    session.receive(dict(type="arm", values=[1500] * 4))
    assert not session.armed
    session.receive(dict(type="arm", values=[1500, 1500, 1500, 1000]))
    for _ in range(10):
        session.receive(dict(type="control", values=[1500] * 4))
        session.step()
    assert session.armed and not session.ground and session.throttle_fraction == .5
    before = session.snapshot()
    model = json.loads(path.read_text())
    model["mass"] *= 1.2
    path.write_text(json.dumps(model))
    session.receive(dict(type="reload_model"))
    assert session.snapshot()["position"] == before["position"]
    assert session.snapshot()["hover_throttle"] > before["hover_throttle"]
    path.write_text("{}")
    session.receive(dict(type="reload_model"))
    assert session.model_revision == 1
    session.last_input -= 1
    session.step()
    assert not session.armed
    session.receive(dict(type="reset"))
    assert session.ground and session.sim.get_time() == 0

def test_invalid_rc_idles_only_affected_environments():
    sim = BatchedDroneSimulator(num_envs=3)
    state = sim.step_rc([[1500, 1500, float("nan"), 2000], [1500] * 4, [1500, 1500, 1500, 2001]])
    assert state["rotor_speeds"][[0, 2]].count_nonzero() == 0
    assert state["rotor_speeds"][1].min() > 0
    sim.reset([])
    assert sim.steps.tolist() == [1, 1, 1]
