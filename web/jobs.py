"""Run one local training or evaluation job at a time."""
from argparse import Namespace
from functools import lru_cache
from functools import partial
from pathlib import Path
import hashlib
from multiprocessing import get_context
import os
import json
import signal
from threading import Lock, Thread
from tempfile import TemporaryDirectory

from learning.config import RunConfig, TrainingConfig, Parameters, evaluation_config, load_config, parameters_dict, parse_config, parse_parameters, save_config
from ghost_racer.main import execute_simulation
from learning.train import run_training
from learning.evaluate import evaluate
from sim_env.client import ROOT
from sim_env.circuit import load_course

workers = get_context("spawn")
LAYOUTS = ROOT / "sim_env/layouts"


@lru_cache(maxsize=64)
def model_digest(path, modified_ns):
    # The standard actor is replaced after training.
    return hashlib.sha256(path.read_bytes()).hexdigest()


@lru_cache(maxsize=256)
def report_label(path):
    record = json.loads(path.read_text())
    c = record["conditions"]
    return dict(laps=c.get("laps", 1), actor=record["actor"], course=c["course"], source=c["source"],
                seed=c["seed"], episodes=c["episodes"])


def comparable_conditions(record):
    conditions = record["conditions"].copy()
    conditions.setdefault("laps", 1)
    parameters = Parameters()
    defaults = parameters_dict(parameters)
    defaults["airframe"] = parameters.airframe.simulator_parameters()
    for group in ("airframe", "betaflight", "reward"):
        conditions.setdefault(group, defaults[group])
    if isinstance(conditions.get("mock"), dict):
        conditions["mock"] = {"noise_distribution": "normal", **conditions["mock"]}
    return conditions


def file_name(path):
    return path.name


def integer(data, key, default, low, high):
    value = data.get(key, default)
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{key} は {low}〜{high} の整数で指定してください")
    return value


def send_progress(sender, step, episode, passed):
    sender.send((step, episode, passed))


def run_simulation(config, actor_path, seconds, output, on_event):
    args = Namespace(mode="sim", config=None, actor=actor_path, seconds=seconds, seed=config.seed,
                     detector=None, noise=.35, frame_output=None, camera_delay_ms=None,
                     telemetry_delay_ms=None, stick_delay_ms=None)
    execute_simulation(args, config, on_event=on_event, output=output, prepare=True)


def run_job(function, config, options, sender):
    os.setsid()
    with sender:
        try:
            progress = partial(send_progress, sender)
            if function is run_simulation:
                function(config, **options, on_event=sender.send)
            elif function is run_training:
                # The user may edit the saved profile while this job is starting.
                with TemporaryDirectory() as directory:
                    path = Path(directory) / "config.json"
                    save_config(path, config)
                    run_training(path, on_progress=progress)
            else:
                function(config, **options, on_progress=progress)
        except KeyboardInterrupt:
            return
        except Exception as error:
            sender.send(str(error))
            raise


class Jobs:
    def __init__(self, output):
        self.output = output
        self.configs = output.parent / "configs"
        self.episodes = 0
        self.courses = {path.stem: path for path in sorted(LAYOUTS.glob("*.json"))}
        self.lock = Lock()
        self.process = None
        self.mode = self.course = None
        self.error = ""
        self.sim_phase = self.sim_run = None
        self.gates_passed = self.gates_goal = 0
        self.status = "idle"
        self.step = self.episode = self.requested = 0

    @property
    def layouts(self):
        return {name: load_course(path)["gates"] for name, path in self.courses.items()}

    def models(self):
        paths = sorted((self.output / "models").glob("*/actor.pt"), reverse=True)
        legacy = self.output / "actor.pt"
        if legacy.is_file():
            paths.append(legacy)
        paths.sort(key=lambda p: p.stat().st_mtime_ns, reverse=True)
        return {p.relative_to(self.output).as_posix(): p for p in paths if p.is_file()}

    def snapshot(self):
        with self.lock:
            models = self.models()
            replays = self.output / "replays"
            reports = sorted(replays.glob("**/reports/*.json"), key=file_name, reverse=True)
            return dict(
                configs=sorted(p.name for p in self.configs.glob("*.json")), episodes=self.episodes,
                status=self.status, mode=self.mode, simPhase=self.sim_phase, simRun=self.sim_run, jobCourse=self.course, error=self.error,
                passed=self.gates_passed, targetGates=self.gates_goal,
                step=self.step, episode=self.episode, requested=self.requested,
                actor=bool(models), courses=list(self.courses), layouts=self.layouts,
                models={key: model_digest(p, p.stat().st_mtime_ns) for key, p in models.items()},
                reports={str(p.relative_to(replays)): report_label(p) for p in reports},
                replays=sorted((str(p.relative_to(replays)) for p in replays.rglob("*.json")
                                if p.parent.name != "reports"), reverse=True),
            )

    def report(self, path):
        record = json.loads(path.read_text())
        for other in sorted(path.parent.glob("*.json"), reverse=True):
            if other == path:
                continue
            candidate = json.loads(other.read_text())
            if comparable_conditions(candidate) == comparable_conditions(record) and candidate["actor"] != record["actor"]:
                record["comparison"] = dict(actor=candidate["actor"], summary=candidate["summary"])
                break
        return record

    def profile_path(self, name):
        if not isinstance(name, str) or Path(name).name != name or not name.endswith(".json"):
            raise ValueError("設定ファイル名には .json を指定してください")
        path = self.configs / name
        if path.is_symlink():
            raise ValueError("設定ファイルのパスが不正です")
        return path

    def check_profile(self, config):
        root = self.output.resolve()
        if config.course.resolve() not in self.courses.values():
            raise ValueError("一覧からコースを選択してください")
        config = evaluation_config(config)
        if config.replays and not config.replays.resolve().is_relative_to(root / "replays"):
            raise ValueError("リプレイの保存先は runs/replays 以下に指定してください")
        if config.replays and "reports" in config.replays.resolve().relative_to(root / "replays").parts:
            raise ValueError("reports は集計結果の予約ディレクトリです")

    def saved_job(self, data):
        if isinstance(data["config"], dict):
            config = parse_config(data["config"])
        else:
            path = self.profile_path(data["config"])
            if not path.is_file():
                raise ValueError("設定ファイルが見つかりません")
            config = load_config(path)
        self.check_profile(config)
        if data.get("mode") == "train":
            return run_training, config, {}
        if data.get("mode") not in ("evaluate", "sim"):
            raise ValueError("実行モードが不正です")
        models = self.models()
        model = data.get("model")
        if not isinstance(model, str) or model not in models:
            raise ValueError("実行するモデルを選択してください")
        if data["mode"] == "sim":
            seconds = integer(data, "seconds", 10, 1, 600)
            return run_simulation, config, dict(actor_path=models[model], seconds=seconds, output=self.output / "sim")
        evaluated = evaluation_config(config)
        return evaluate, evaluated, dict(actor_path=models[model], source=evaluated.source)

    def job_config(self, data):
        if "config" in data:
            return self.saved_job(data)
        mode, course, count = data.get("mode"), data.get("course"), data.get("count")
        if mode not in ("train", "evaluate") or not isinstance(course, str) or course not in self.courses or type(count) is not int:
            raise ValueError("Check the mode, course, and run count.")
        seed = integer(data, "seed", 7, 0, 2**32 - 1)
        laps = integer(data, "laps", 1, 1, 100)
        seconds = integer(data, "secondsPerLap", 30, 1, 600) * laps
        max_steps = integer(data, "stepsPerLap", 3000, 1, 30000) * laps
        common = dict(course=self.courses[course], seed=seed, laps=laps, seconds=seconds,
                      max_steps=max_steps, settings=parse_parameters(data.get("settings", {})), replays=self.output / "replays")
        if mode == "train":
            if not 2 <= count <= 10_000_000:
                raise ValueError("学習ステップ数は2〜10000000です")
            batch = integer(data, "batch", 64, 2, count)
            rollout = integer(data, "rollout", 0, 0, count)
            if count % batch:
                raise ValueError("学習ステップ数をバッチサイズの倍数にしてください")
            if rollout == 0:
                upper = max(batch, min(count, 2048) // batch * batch)
                rollout = next(n for n in range(upper, batch-1, -batch) if count % n == 0)
            if rollout % batch or count % rollout:
                raise ValueError("ロールアウトはバッチサイズの倍数、学習ステップ数はロールアウトの倍数にしてください")
            truth = integer(data, "truthSteps", 2048, 0, 10_000_000)
            config = TrainingConfig(**common, steps=count, rollout_steps=rollout, batch_size=batch,
                                    truth_steps=truth)
            return run_training, config, {}
        if not 1 <= count <= 100:
            raise ValueError("Evaluation runs must be between 1 and 100.")
        source = data.get("source", "mock")
        if source not in ("mock", "truth"):
            raise ValueError("Invalid evaluation input.")
        models = self.models()
        model = data.get("model", next(iter(models), None))
        if not isinstance(model, str) or model not in models:
            raise ValueError("評価する学習済みモデルを選んでください。")
        return evaluate, RunConfig(**common, episodes=count), dict(actor_path=models[model], source=source)

    def start(self, data):
        function, config, options = self.job_config(data)
        with self.lock:
            if self.process is not None:
                raise RuntimeError("別のジョブを実行中です")
            receiver, sender = workers.Pipe(duplex=False)
            process = workers.Process(target=run_job, args=(function, config, options, sender))
            try:
                process.start()
            except BaseException:
                receiver.close()
                raise
            finally:
                sender.close()
            self.process = process
            self.error = ""
            self.mode, self.course = data["mode"], config.course.resolve().stem
            evaluated = evaluation_config(config)
            self.episodes = evaluated.episodes
            self.sim_run = None
            self.sim_phase = "preparing" if self.mode == "sim" else None
            self.status = "running"
            self.step = self.gates_passed = 0
            self.episode = int(self.mode == "evaluate")
            self.gates_goal = evaluated.laps * len(self.layouts[self.course])
            self.requested = config.steps if self.mode == "train" else config.episodes
            if function is run_simulation:
                self.requested = options["seconds"] * 100
            self.monitor = Thread(target=self._collect, args=(process, receiver), daemon=True)
            self.monitor.start()

    def _collect(self, process, receiver):
        diagnostic = ""
        with receiver:
            try:
                while True:
                    message = receiver.recv()
                    if isinstance(message, str):
                        diagnostic = message
                    elif isinstance(message, dict):
                        with self.lock:
                            self.step, self.sim_phase, self.sim_run = message["step"], message["phase"], message["run_id"]
                    else:
                        with self.lock:
                            self.step, self.episode, self.gates_passed = message
            except EOFError:
                pass
        process.join()
        with self.lock:
            if self.status == "stopping":
                self.status = "stopped"
            elif process.exitcode:
                self.status = "failed"
                self.error = diagnostic or f"ジョブが終了しました (code {process.exitcode})"
            else:
                self.status = "completed"
            self.process = None

    def stop(self):
        with self.lock:
            if self.process is not None and self.status == "running":
                self.status = "stopping"
                try:
                    os.kill(self.process.pid, signal.SIGINT)
                except ProcessLookupError:
                    pass
            return self.monitor if self.process is not None else None
