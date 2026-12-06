"""Persistent Gazebo/SITL; replace only the airframe between isolated episodes.

The world clock stays monotonic for the FC scheduler. Each reset disarms the FC,
replaces the model (including contacts, rotors and randomized physics), clears
bridge noise/delay/battery state, settles the sensors, then arms for launch.
Course geometry and FC settings remain fixed for the lifetime of a worker.
"""
from collections import deque
import json
import os
from pathlib import Path
import sys
import tempfile
import xml.etree.ElementTree as ET

from gz.math7 import Pose3d, Vector3d
from gz.msgs10.boolean_pb2 import Boolean
from gz.msgs10.entity_pb2 import Entity
from gz.msgs10.entity_factory_pb2 import EntityFactory
from gz.sim8 import Link, Model, TestFixture, World, world_entity
from gz.transport13 import Node
import numpy as np

from sim_env.build_course import build_world
from sim_env.sitl import FlightController, NEUTRAL, channels

PHYSICS_STEPS = 5  # 100 Hz stick commands, 500 Hz physics


def xyz(vector):
    return [vector.x(), vector.y(), vector.z()]


class WorldRunner:
    def __init__(self, path):
        self.model = None
        self.initial = None
        self.impulse = None
        self.positions = None
        self.state = None
        self.pose_history = {}
        self.record_poses = False
        self.node = Node()
        self.fixture = TestFixture(str(path))
        self.fixture.on_pre_update(self.prepare)
        self.fixture.on_post_update(self.measure)
        self.fixture.finalize()

    def prepare(self, info, ecm):
        if self.model is None or not self.model.valid(ecm):
            world = World(world_entity(ecm))
            entity = world.model_by_name(ecm, "whoop")
            self.model = Model(entity) if entity else None
            if self.model is None:
                return
            self.body = Link(self.model.link_by_name(ecm, "body"))
            self.body.enable_velocity_checks(ecm)
        if self.initial is not None:
            launch = self.initial
            self.model.set_world_pose_cmd(ecm, Pose3d(*launch["pose"]))
            self.impulse, self.initial = launch, None
        elif self.impulse is not None:
            # Apply one impulse after teleportation. A persistent Gazebo velocity
            # command would override gravity and rotor forces on subsequent ticks.
            dt = info.dt.total_seconds()
            inertia = self.body.world_inertial(ecm)
            force = Vector3d(*self.impulse["velocity"]) * (inertia.mass_matrix().mass() / dt)
            rate = self.body.world_pose(ecm).rot().rotate_vector(Vector3d(*self.impulse["rates"]))
            torque = self.body.world_inertia_matrix(ecm) * rate / dt
            self.body.add_world_wrench(ecm, force, torque)
            self.impulse = None

    def measure(self, info, ecm):
        if self.model is None or not self.model.valid(ecm):
            return
        pose = self.body.world_pose(ecm)
        q = pose.rot()
        rates = q.rotate_vector_reverse(self.body.world_angular_velocity(ecm))
        self.state = dict(
            timestamp=info.sim_time.total_seconds(),
            position=xyz(pose.pos()),
            velocity=xyz(self.body.world_linear_velocity(ecm)),
            orientation=[q.w(), q.x(), q.y(), q.z()],
            rates=xyz(rates),
        )

        if self.record_poses:
            self.pose_history[round(self.state["timestamp"], 6)] = self.state
            if len(self.pose_history) > self.history_ticks:
                del self.pose_history[next(iter(self.pose_history))]

        if self.positions is not None:
            self.positions.append(self.state["position"])

    def advance(self, ticks):
        if not self.fixture.server().run(True, ticks, False):
            raise RuntimeError("Gazebo failed to advance")

    def request(self, operation, message):
        ok, response = self.node.request(
            f"/world/race/{operation}", message, type(message), Boolean, 5000
        )
        if not ok or not response.data:
            raise RuntimeError(f"Gazebo model {operation} failed")

    def replace_airframe(self, sdf):
        self.positions = self.initial = self.impulse = None
        self.request("remove", Entity(name="whoop", type=Entity.MODEL))
        for _ in range(100):
            self.advance(1)
            if self.model is None:
                break
        else:
            raise RuntimeError("Gazebo did not remove the previous airframe")
        self.state = None
        model_sdf = ET.Element("sdf", version="1.9")
        model_sdf.append(ET.fromstring(sdf).find("world/model[@name='whoop']"))
        self.request("create", EntityFactory(sdf=ET.tostring(model_sdf, encoding="unicode")))
        for _ in range(100):
            self.advance(1)
            if self.state is not None:
                return
        raise RuntimeError("Gazebo did not create the next airframe")


class Session:
    def __init__(self, request, directory):
        self.course = request["course"]
        self.settings = request.get("betaflight")
        self.rng = np.random.default_rng(request["seed"])
        self.camera = request.get("camera", False)
        self.commands = deque()
        path = Path(directory, "race.sdf")
        path.write_text(build_world(self.course, self.rng, request["randomize"], request.get("airframe"), self.camera))
        self.fc = FlightController(directory, request["seed"], request["randomize"], self.settings)
        try:
            self.world = WorldRunner(path)
            self.sensors = None
            if self.camera:
                from sim_env.sensors import Sensors
                self.sensors = Sensors(self.world.node)
        except BaseException:
            self.fc.close()
            raise
        self.first = True

    def reset(self, request):
        if request["course"] != self.course or request.get("betaflight") != self.settings:
            raise ValueError("Close the simulator before changing its course or Betaflight settings")
        if request.get("camera", False) != self.camera:
            raise ValueError("Start a new worker to change camera mode")
        delays = dict(camera=35, telemetry=12, sticks=4 if self.camera else 0)
        delays.update(request.get("delays_ms", {}))
        if any(not np.isfinite(ms) or ms < 0 for ms in delays.values()):
            raise ValueError("Delays must be finite and non-negative")
        self.delays = {key: ms / 1000 for key, ms in delays.items()}
        self.world.history_ticks = 500 + int(np.ceil(delays["camera"] / 2))
        self.random_stick_delay = "sticks" not in request.get("delays_ms", {}) and request["randomize"]
        self.commands.clear()
        self.world.pose_history.clear()
        self.world.record_poses = self.camera and request.get("labels", False)
        self.randomize = request["randomize"]
        self.fc.check()
        self.fc.sticks[:] = NEUTRAL
        if self.first:
            self.world.advance(1250)  # Gyro calibration and the FC arming grace period, once.
            self.first = False
        else:
            for _ in range(10):
                self.world.advance(50)
                if self.fc.disarmed(self.world.state["timestamp"]):
                    break
            else:
                raise RuntimeError("Betaflight failed to disarm before reset")
            self.fc.reset_noise(request["seed"], self.randomize, reset_fc=True)
            self.rng = np.random.default_rng(request["seed"])
            sdf = build_world(self.course, self.rng, self.randomize, request.get("airframe"), self.camera)
            self.world.replace_airframe(sdf)
            # Low throttle clears PID I terms; stationary samples flush sensor filters.
            self.world.advance(250)
        for _ in range(12):
            self.fc.check()
            self.fc.sticks[4] = 1000
            self.world.advance(100)
            self.fc.sticks[4] = 2000
            self.world.advance(200)
            if self.fc.armed(self.world.state["timestamp"], require_all=True):
                break
        else:
            raise RuntimeError(f"Betaflight failed to arm (seed={request['seed']}, Gazebo={self.world.state})")
        self.fc.sticks[:] = channels(request["action"])
        self.world.initial = request["launch"]
        self.world.advance(2)
        if self.camera:
            self.sensors.reset(self.world.state["timestamp"], request.get("noise", 0.35),
                               request["seed"], self.world.record_poses, self.delays)
        return dict(self.world.state, armed=True)

    def step(self, action):
        self.fc.check()
        self.world.positions = []
        now = self.world.state["timestamp"]
        delay_ticks = int(np.ceil(self.delays["sticks"] / .002))
        if self.random_stick_delay:
            delay_ticks += int(self.rng.integers(0, 4))
        self.commands.append((now + delay_ticks * 0.002, channels(action)))
        end = now + PHYSICS_STEPS * 0.002
        while self.commands and self.commands[0][0] < end - 1e-9:
            due, sticks = self.commands.popleft()
            ticks = round((due - self.world.state["timestamp"]) / 0.002)
            if ticks > 0:
                self.world.advance(ticks)
            self.fc.sticks[:] = sticks
        self.world.advance(round((end - self.world.state["timestamp"]) / 0.002))
        sample = dict(self.world.state, positions=self.world.positions,
                      armed=self.fc.armed(self.world.state["timestamp"]))
        if self.sensors:
            sample.update(self.sensors.receive(sample["timestamp"]))
            if self.world.record_poses:
                for frame in sample["frames"]:
                    frame["pose"] = self.world.pose_history[round(frame["timestamp"], 6)]
        return sample


def serve(output):
    session = None
    with tempfile.TemporaryDirectory(prefix="race-") as directory:
        try:
            for line in sys.stdin:
                message = json.loads(line)
                if isinstance(message, dict) and "reset" in message:
                    request = message["reset"]
                    if session is None:
                        session = Session(request, directory)
                    sample = session.reset(request)
                elif isinstance(message, list) and session is not None:
                    sample = session.step(message)
                else:
                    raise ValueError("Expected an episode reset or an action after reset")
                payloads = sample.pop("_payloads", ())
                output.write((json.dumps(sample, allow_nan=False) + "\n").encode())
                for payload in payloads:
                    output.write(payload)
                output.flush()
        finally:
            if session is not None:
                session.fc.close()


if __name__ == "__main__":
    # Gazebo plugins log from C++. Reserve the original stdout for JSON replies.
    with os.fdopen(os.dup(1), "wb") as output:
        os.dup2(2, 1)
        serve(output)
