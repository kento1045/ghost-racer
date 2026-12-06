import json
from unittest.mock import patch

import pytest

from learning.config import RunConfig, config_dict, evaluation_config, load_config, parse_config, save_config
from web.jobs import Jobs


def test_profile_round_trip_includes_all_defaults(tmp_path):
    path = tmp_path / "flight.json"
    config = parse_config({"seed": 23, "settings": {"ppo": {"gamma": 0.95}}})
    save_config(path, config)
    data = json.loads(path.read_text())
    assert data["settings"]["reward"]["lambda_perc"] == 0.0
    assert data["training"]["seed"] == data["evaluation"]["seed"] == 23
    assert data["training"]["seconds"] == data["evaluation"]["seconds"] == 30
    assert data["settings"]["airframe"]["mass_g"] == 26
    assert data["settings"]["mock"]["camera_position_body"] == [0, 0, 0]
    assert load_config(path).settings.ppo.gamma == 0.95


@pytest.mark.parametrize("data", [
    {"laps": True},
    {"settings": {"reward": {"lambda_perc": -1}}},
    {"settings": {"ppo": {"gamma": 2}}},
    {"settings": {"airframe": {"izzz": 1e-6}}},
    {"settings": {"mock": {"camera_position_body": [0, 0]}}},
    {"evaluation": {"laps": True}},
    {"evaluation": {"seconds": 0}},
    {"evaluation": {"source": "invalid"}},
    {"evaluation": {"steps": 1024}},
    {"training": {"episodes": 2}},
    {"training": []},
    {"evaluation": None},
    {"training": {}, "laps": 3},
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


def test_start_with_inline_settings(tmp_path):
    jobs = Jobs(tmp_path / "runs")
    profile = {"steps": 1024, "settings": {"reward": {"lambda_perc": 0.2}}}
    profile["replays"] = str(jobs.output / "replays")
    _, config, _ = jobs.job_config({"mode": "train", "config": profile})
    assert config.steps == 1024
    assert config.settings.reward.lambda_perc == 0.2

    profile["output"] = str(tmp_path / "outside")
    with pytest.raises(ValueError):
        jobs.job_config({"mode": "train", "config": profile})


def test_thrust_coefficient_units(tmp_path):
    for value, expected in [(3e-7, 300), (3.005e-7, 300.5), (1e-9, 1), (1e-5, 10000)]:
        config = parse_config({"settings": {"airframe": {"thrust_coefficient": value}}})
        path = tmp_path / "flight.json"
        save_config(path, config)
        airframe = json.loads(path.read_text())["settings"]["airframe"]
        assert airframe["thrust_coefficient_nn"] == expected
        assert "thrust_coefficient" not in airframe
        model = load_config(path).settings.airframe.simulator_parameters()
        assert model["thrust_coefficient"] == pytest.approx(value, abs=0)


def test_phase_settings_round_trip_and_defaults(tmp_path):
    config = parse_config({
        "training": {"seed": 11, "laps": 2, "seconds": 45, "max_steps": 2000},
        "evaluation": {"seed": 23, "laps": 3, "episodes": 4, "source": "truth"},
    })
    path = tmp_path / "profile.json"
    save_config(path, config)
    loaded = load_config(path)
    assert (loaded.seed, loaded.laps, loaded.seconds, loaded.max_steps) == (11, 2, 45, 2000)
    evaluated = evaluation_config(loaded)
    assert (evaluated.seed, evaluated.laps, evaluated.seconds, evaluated.max_steps) == (23, 3, 90, 9000)
    assert (evaluated.episodes, evaluated.source) == (4, "truth")
    assert evaluated.settings is loaded.settings
    assert json.dumps(config_dict(loaded)) == json.dumps(config_dict(config))
    standalone = parse_config(config_dict(loaded), RunConfig)
    assert standalone.laps == 3
    assert evaluation_config(parse_config({"training": {"laps": 5}})).laps == 1


def test_legacy_limits_apply_to_both_phases():
    config = parse_config({"laps": 3, "seed": 17, "episodes": 2, "source": "truth"})
    evaluated = evaluation_config(config)
    assert (config.seconds, config.max_steps) == (90, 9000)
    assert (evaluated.laps, evaluated.seed, evaluated.episodes, evaluated.source) == (3, 17, 2, "truth")


def test_web_evaluation_uses_evaluation_section(tmp_path):
    jobs = Jobs(tmp_path / "runs")
    actor = jobs.output / "actor.pt"
    actor.parent.mkdir()
    actor.touch()
    profile = {
        "training": {"laps": 1},
        "evaluation": {"laps": 3, "episodes": 4, "seed": 23, "source": "truth",
                       "replays": str(jobs.output / "replays")},
    }
    _, config, options = jobs.job_config({"mode": "evaluate", "config": profile, "model": "actor.pt"})
    assert (config.laps, config.episodes, config.seed) == (3, 4, 23)
    assert options == {"actor_path": actor, "source": "truth"}
    profile["evaluation"]["replays"] = str(tmp_path / "outside")
    with pytest.raises(ValueError):
        jobs.job_config({"mode": "train", "config": profile})


def test_each_environment_receives_its_phase_limits(tmp_path):
    from learning.evaluate import evaluate
    from learning.train import make_race_env

    config = parse_config({"training": {"laps": 2}, "evaluation": {"laps": 3}})
    actor = tmp_path / "actor.pt"
    actor.write_bytes(b"test")
    with patch("learning.train.GateEnv", side_effect=RuntimeError("stop at environment")) as training:
        with pytest.raises(RuntimeError, match="stop at environment"):
            make_race_env({}, config)
    with patch("learning.evaluate.Actor.load"), patch("learning.evaluate.subprocess.run"), \
            patch("learning.evaluate.load_course", return_value={}), \
            patch("learning.evaluate.RaceEnv", side_effect=RuntimeError("stop at environment")) as evaluation:
        config.evaluation.replays = tmp_path / "replays"
        with pytest.raises(RuntimeError, match="stop at environment"):
            evaluate(config, actor)
    for constructor, laps in ((training, 2), (evaluation, 3)):
        assert constructor.call_args.kwargs["laps"] == laps
        assert constructor.call_args.kwargs["max_seconds"] == 30 * laps
        assert constructor.call_args.kwargs["max_steps"] == 3000 * laps


def test_simulation_and_training_share_profile_delays(tmp_path):
    from learning.train import make_race_env
    from web.jobs import run_simulation

    jobs = Jobs(tmp_path / "runs")
    actor = jobs.output / "models" / "test" / "actor.pt"
    actor.parent.mkdir(parents=True)
    actor.touch()
    delays = {"camera": 65, "telemetry": 32, "sticks": 24}
    profile = {"settings": {"delays_ms": delays}, "training": {"observations": "simulation"},
               "evaluation": {"replays": str(jobs.output / "replays")}}
    job = {"mode": "sim", "seconds": 2, "config": profile, "model": "models/test/actor.pt"}
    function, config, options = jobs.job_config(job)
    assert function is run_simulation
    assert options == dict(actor_path=actor, seconds=2, output=jobs.output / "sim")
    with patch("learning.train.GateEnv", side_effect=RuntimeError("configured")) as factory:
        with pytest.raises(RuntimeError, match="configured"):
            make_race_env({}, config)
        assert factory.call_args.kwargs["sensor_delays"] == delays
    assert config_dict(config)["settings"]["delays_ms"] == delays
    with pytest.raises(ValueError):
        jobs.job_config({**job, "model": "../actor.pt"})
    with pytest.raises(ValueError):
        jobs.job_config({**job, "seconds": 0})
    assert "observations" not in config_dict(config)["training"]
    for key in delays:
        with pytest.raises(ValueError):
            parse_config({"settings": {"delays_ms": {key: 0}}})
    with pytest.raises(ValueError):
        parse_config({"settings": {"delays_ms": {"camera": -1}}})
