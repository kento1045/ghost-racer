"""Local WebSocket bridge to the RotorPy simulator."""
import argparse
import asyncio
import contextlib
import json
import math
from pathlib import Path
import sys
import time

from aiohttp import web

ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT.parents[1]
SIMULATOR_ROOT = PROJECT_ROOT / "sim_env"
sys.path.insert(0, str(PROJECT_ROOT))
from sim_env.simulator import DroneSimulator
from sim_env.rotorpy_backend import AIR65
from sim_env.fpv_camera import FlightLog, gate_rgb

TIMEOUT = 0.35


class FlightSession:
    def __init__(self, model, hz, device="cpu"):
        self.flight_log = None
        self.model_path = model
        self.reload_status = ""
        self.model_revision = 0
        self.sim = DroneSimulator(model, hz, device=device)
        self.control = [1500, 1500, 1500, 1000]
        self.armed = False
        self.last_input = 0.0
        self.message = "DISARMED"
        self.dropped_steps = 0
        self.ground = True

    def stop(self, reason):
        if self.armed and self.flight_log is not None:
            self.flight_log.record_arm(self.sim.get_time(), False)
        self.armed = False
        self.control = [1500, 1500, 1500, 1000]
        self.message = reason

    def receive(self, data):
        kind = data.get("type")
        if kind == "reload_model":
            try:
                self.sim.reload_model(self.model_path)
            except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
                self.reload_status = f"読み込み失敗: {error}"
            else:
                self.model_revision += 1
                self.reload_status = "パラメータを反映しました"
        elif kind == "reset":
            self.sim.reset()
            self.ground = True
            self.stop("RESET")
            self.dropped_steps = 0
        elif kind == "disarm":
            self.stop("DISARMED")
        elif kind in ("control", "arm"):
            values = data.get("values")
            if (not isinstance(values, list) or len(values) != 4
                    or any(isinstance(v, bool) or not isinstance(v, (int, float))
                           or not math.isfinite(v) for v in values)
                    or any(not 1000 <= v <= 2000 for v in values)):
                self.stop("INVALID INPUT")
                return
            self.last_input = time.monotonic()
            if kind == "arm":
                if values[3] > 1050:
                    self.stop("THROTTLE NOT LOW")
                    return
                self.armed = True
                if self.flight_log is not None:
                    self.flight_log.record_arm(self.sim.get_time(), True)
                self.message = "ARMED"
            if self.armed:
                self.control = values

    @property
    def throttle_fraction(self):
        return (self.control[3] - 1000) / 1000

    def log_state(self):
        if self.flight_log is not None:
            self.flight_log.append(self.sim, self.throttle_fraction, control=self.control,
                                   armed=self.armed, dropped_steps=self.dropped_steps)

    def step(self):
        if self.armed and time.monotonic() - self.last_input > TIMEOUT:
            self.stop("INPUT TIMEOUT")
        if not self.armed:
            # Freeze the session when disarmed; re-arm is allowed only at low throttle.
            return
        self.sim.set_control(*self.control)
        self.sim.update()
        self.log_state()
        self.ground = bool(self.sim.get_position()[2] <= 0)

    def snapshot(self):
        return {"type": "state", "time": self.sim.get_time(),
                "position": self.sim.get_position().tolist(),
                "quaternion": self.sim.get_quaternion().tolist(),
                "velocity": self.sim.get_velocity().tolist(),
                "angular_velocity": self.sim.get_angular_velocity().tolist(),
                "control": self.control, "armed": self.armed,
                "reload_status": self.reload_status,
                "camera_tilt_deg": self.sim.camera_tilt_deg,
                "model_revision": self.model_revision,
                "message": self.message, "ground": self.ground,
                "hz": self.sim.update_hz, "dropped_steps": self.dropped_steps,
                "hover_throttle": self.sim.hover_throttle}


async def run_physics(session, ws):
    dt = session.sim.dt
    now = time.monotonic()
    next_tick = now + dt
    next_send = now
    while not ws.closed:
        now = time.monotonic()
        steps = 0
        while now >= next_tick and steps < 10:
            session.step()
            next_tick += dt
            steps += 1
        if now >= next_tick:
            skipped = int((now - next_tick) / dt) + 1
            if session.armed:
                session.dropped_steps += skipped
            next_tick += skipped * dt
        if now >= next_send:
            await ws.send_json(session.snapshot())
            next_send = now + 1 / 50
        await asyncio.sleep(max(0.0, min(next_tick, next_send) - time.monotonic()))


async def index(request):
    return web.FileResponse(ROOT / "index.html", headers={"Cache-Control": "no-cache"})


async def javascript(request):
    return web.FileResponse(ROOT / "app.js", headers={"Cache-Control": "no-cache"})


async def send_log(ws, log):
    if len(log.rows) < 2:
        await ws.send_json({"type": "fpv_log", "status": "empty"})
        return
    await ws.send_bytes(await asyncio.to_thread(log.encode))


async def websocket(request):
    # Only the local page may open this endpoint in a browser.
    origin = request.headers.get("Origin")
    if origin and origin not in (f"http://{request.host}", f"https://{request.host}"):
        raise web.HTTPForbidden()
    ws = web.WebSocketResponse(max_msg_size=4096, heartbeat=15)
    await ws.prepare(request)
    session = FlightSession(request.app["model"], request.app["hz"], request.app["device"])
    await ws.send_json({"type": "course", "course": request.app["course"]})
    task = asyncio.create_task(run_physics(session, ws))
    export = None
    try:
        async for msg in ws:
            if msg.type == web.WSMsgType.TEXT:
                try:
                    data = json.loads(msg.data)
                    if not isinstance(data, dict):
                        continue
                    kind = data.get("type")
                    if kind == "fpv_start":
                        if session.flight_log is None and (export is None or export.done()):
                            session.flight_log = FlightLog(request.app["course"], session.sim.model_config,
                                                           session.sim.camera_tilt_deg)
                            session.log_state()
                            await ws.send_json({"type": "fpv_log", "status": "recording"})
                        continue
                    if session.flight_log is not None and kind in ("fpv_stop", "reset", "reload_model"):
                        export = asyncio.create_task(send_log(ws, session.flight_log))
                        session.flight_log = None
                    session.receive(data)
                except (ValueError, TypeError, OverflowError):
                    session.stop("INVALID MESSAGE")
            elif msg.type == web.WSMsgType.ERROR:
                break
    finally:
        session.stop("DISCONNECTED")
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError, ConnectionError):
            await task
        if export is not None:
            with contextlib.suppress(ConnectionError):
                await export
    return ws


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=AIR65)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--course", type=Path, default=SIMULATOR_ROOT / "hairpin.json")
    parser.add_argument("--hz", type=float, default=100)
    parser.add_argument("--port", type=int, default=8767)
    args = parser.parse_args()
    DroneSimulator(args.model, args.hz, device=args.device).update()  # Warm up before serving.
    app = web.Application()
    with args.course.open(encoding="utf-8") as stream:
        course = json.load(stream)
    app["course"] = {**course, "gate_rgb": list(gate_rgb(course))}
    app["model"] = args.model
    app["hz"] = args.hz
    app["device"] = args.device
    app.add_routes([web.get("/", index), web.get("/app.js", javascript),
                    web.get("/ws", websocket)])
    web.run_app(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
