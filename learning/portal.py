"""Local browser controls for the learning.train CLI."""
from functools import lru_cache
import hashlib
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import signal
import subprocess
import sys
from threading import Lock, Thread
from urllib.parse import unquote
import webbrowser

from learning.settings import SCHEMA, resolve_settings
from sim_env.client import ROOT

HOST = "127.0.0.1"
PORT = 8766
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
    defaults = resolve_settings({})
    for group in ("airframe", "betaflight"):
        conditions.setdefault(group, defaults[group])
    if isinstance(conditions.get("mock"), dict):
        conditions["mock"] = {"noise_distribution": "normal", **conditions["mock"]}
    return conditions


def integer(data, key, default, low, high):
    value = data.get(key, default)
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f"{key} は {low}〜{high} の整数で指定してください")
    return value


class Jobs:
    def __init__(self, output):
        self.output = output
        self.courses = {path.stem: path for path in sorted(LAYOUTS.glob("*.json"))}
        self.layouts = {name: json.loads(path.read_text())["gates"] for name, path in self.courses.items()}
        self.lock = Lock()
        self.process = None
        self.mode = self.course = None
        self.error = ""
        self.gates_passed = self.gates_goal = 0
        self.status = "idle"
        self.step = self.episode = self.requested = 0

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
            reports = sorted((replays / "reports").glob("*.json"), reverse=True)
            return dict(
                status=self.status, mode=self.mode, jobCourse=self.course, error=self.error,
                passed=self.gates_passed, targetGates=self.gates_goal,
                step=self.step, episode=self.episode, requested=self.requested,
                actor=bool(models), courses=list(self.courses), layouts=self.layouts,
                models={key: model_digest(p, p.stat().st_mtime_ns) for key, p in models.items()},
                reports={p.name: report_label(p) for p in reports},
                replays=sorted((p.name for p in replays.glob("*.json")), reverse=True),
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

    def start(self, data):
        mode, course, count = data.get("mode"), data.get("course"), data.get("count")
        if mode not in ("train", "evaluate") or course not in self.courses or type(count) is not int:
            raise ValueError("Check the mode, course, and run count.")
        args = [sys.executable, "-u", "-m", "learning.train", mode, "--course", self.courses[course]]
        settings = resolve_settings(data.get("settings", {}))
        seed = integer(data, "seed", 7, 0, 2**32 - 1)
        laps = integer(data, "laps", 1, 1, 100)
        seconds = integer(data, "secondsPerLap", 30, 1, 600) * laps
        max_steps = integer(data, "stepsPerLap", 1500, 1, 30000) * laps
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
            args += ["--steps", str(count), "--rollout-steps", str(rollout), "--batch-size", str(batch),
                     "--truth-steps", str(truth), "--output", self.output]
        else:
            if not 1 <= count <= 100:
                raise ValueError("Evaluation runs must be between 1 and 100.")
            source = data.get("source", "mock")
            if source not in ("mock", "truth"):
                raise ValueError("Invalid evaluation input.")
            models = self.models()
            model = data.get("model", next(iter(models), None))
            if not isinstance(model, str) or model not in models:
                raise ValueError("評価する学習済みモデルを選んでください。")
            args = [sys.executable, "-u", "-m", "evaluation.evaluate", "--course", self.courses[course],
                    "--episodes", str(count), "--actor", models[model], "--source", source,
                    "--replays", self.output / "replays"]
        args += ["--laps", str(laps), "--seconds", str(seconds), "--max-steps", str(max_steps),
                 "--seed", str(seed), "--settings", json.dumps(settings)]
        with self.lock:
            if self.process is not None:
                raise RuntimeError("A job is already running. Wait for it to finish before starting another.")
            process = subprocess.Popen([*args, "--progress"], cwd=ROOT, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                       text=True, errors="replace", start_new_session=True)
            self.process = process
            self.error = ""
            self.mode, self.course = mode, course
            self.status = "running"
            self.step = 0
            self.episode = int(mode == "evaluate")
            self.gates_passed = 0
            self.gates_goal = laps * len(self.layouts[course])
            self.requested = count
            Thread(target=self._collect, args=(process,), daemon=True).start()

    def _collect(self, process):
        diagnostic = ""
        with process.stdout:
            for line in process.stdout:
                match = re.fullmatch(r"STEP (\d+) (\d+)(?: (\d+))?\n?", line)
                if match:
                    with self.lock:
                        self.step, self.episode = int(match[1]), int(match[2])
                        self.gates_passed = int(match[3] or 0)
                elif line.strip():
                    diagnostic = line.strip()[-500:]
        code = process.wait()
        with self.lock:
            self.status = ("stopped" if self.status == "stopping" else
                           "failed" if code else "completed")
            self.error = diagnostic if self.status == "failed" else ""
            self.process = None

    def stop(self):
        with self.lock:
            process = self.process
            if process and process.poll() is None and self.status != "stopping":
                self.status = "stopping"
                process.send_signal(signal.SIGINT)  # train.py releases Gazebo in its finally block.
            return process


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def reply(self, status, data):
        html = isinstance(data, bytes)
        payload = data if html else json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", ("text/html" if html else "application/json") + "; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        if self.path == "/":
            self.reply(200, Path(__file__).with_name("portal.html").read_bytes())
        elif self.path == "/replay.js":
            payload = (ROOT / "evaluation/replay.js").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/javascript; charset=utf-8")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        elif self.path.startswith("/api/report/"):
            name = unquote(self.path[len("/api/report/"):])
            path = self.server.jobs.output / "replays/reports" / name
            if Path(name).name != name or not name.endswith(".json") or not path.is_file():
                return self.reply(404, {"error": "Report not found"})
            self.reply(200, self.server.jobs.report(path))
        elif self.path.startswith("/api/replay/"):
            name = unquote(self.path[len("/api/replay/"):])
            path = self.server.jobs.output / "replays" / name
            if Path(name).name != name or not name.endswith(".json") or not path.is_file():
                return self.reply(404, {"error": "Replay not found"})
            self.reply(200, json.loads(path.read_text()))
        elif self.path == "/api/settings":
            self.reply(200, SCHEMA)
        elif self.path == "/api/status":
            self.reply(200, self.server.jobs.snapshot())
        else:
            self.reply(404, {"error": "Page not found."})

    def do_POST(self):
        address = f"{HOST}:{self.server.server_port}"
        if (self.headers.get("Host") != address or
                self.headers.get("Origin") not in (None, f"http://{address}")):
            return self.reply(403, {"error": "Use the local interface to perform this action."})
        if self.headers.get_content_type() != "application/json":
            return self.reply(415, {"error": "Expected JSON."})
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 16384:
                raise ValueError("Invalid request size.")
            data = json.loads(self.rfile.read(size))
            if not isinstance(data, dict):
                raise ValueError("Invalid configuration.")
            if self.path == "/api/start":
                self.server.jobs.start(data)
            elif self.path == "/api/stop":
                self.server.jobs.stop()
            else:
                return self.reply(404, {"error": "Operation not found."})
        except (TypeError, ValueError) as error:
            return self.reply(400, {"error": str(error)})
        except RuntimeError as error:
            return self.reply(409, {"error": str(error)})
        except OSError as error:
            return self.reply(500, {"error": str(error)})
        self.reply(200, self.server.jobs.snapshot())


def main():
    with ThreadingHTTPServer((HOST, PORT), Handler) as server:
        server.jobs = Jobs(ROOT / "runs")
        url = f"http://{HOST}:{PORT}/"
        print(f"Ghost Racer  {url}  (Press Ctrl+C to exit)", flush=True)
        webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            process = server.jobs.stop()
            if process:
                process.wait()


if __name__ == "__main__":
    main()
