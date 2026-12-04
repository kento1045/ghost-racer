import json

import pytest

from learning.config import load_config, parse_config, save_config
from web.jobs import Jobs


def test_profile_round_trip_includes_all_defaults(tmp_path):
    path = tmp_path / "flight.json"
    config = parse_config({"seed": 23, "settings": {"ppo": {"gamma": 0.95}}})
    save_config(path, config)
    data = json.loads(path.read_text())
    assert data["seed"] == 23
    assert data["seconds"] == 30
    assert data["settings"]["airframe"]["mass_g"] == 26
    assert data["settings"]["mock"]["camera_position_body"] == [0, 0, 0]
    assert load_config(path).settings.ppo.gamma == 0.95


@pytest.mark.parametrize("data", [
    {"laps": True},
    {"settings": {"ppo": {"gamma": 2}}},
    {"settings": {"airframe": {"izzz": 1e-6}}},
    {"settings": {"mock": {"camera_position_body": [0, 0]}}},
])
def test_invalid_profile(data):
    with pytest.raises(ValueError):
        parse_config(data)


def test_web_profile_paths(tmp_path):
    jobs = Jobs(tmp_path / "runs")
    with pytest.raises(ValueError):
        jobs.profile_path("../other.json")
    with pytest.raises(ValueError):
        jobs.check_profile(parse_config({"output": str(tmp_path / "outside")}))
