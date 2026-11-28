"""One isolated Gazebo/Betaflight episode, stepped by the training process."""
import json
import os
from pathlib import Path
import sys
import tempfile

from gz.math7 import Pose3d, Vector3d
from gz.sim8 import Link, Model, TestFixture, World, world_entity
import numpy as np

from sim_env.build_course import build_world
from sim_env.sitl import FlightController, channels

PHYSICS_STEPS = 10  # 10 x 2 ms per control decision


def xyz(vector):
    return [vector.x(), vector.y(), vector.z()]


class WorldRunner:
    def __init__(self, path):
        self.model = None
        self.initial = None
        self.impulse = None
        self.positions = None
        self.state = None
        self.fixture = TestFixture(str(path))
        self.fixture.on_pre_update(self.prepare)
        self.fixture.on_post_update(self.measure)
        self.fixture.finalize()

    def prepare(self, info, ecm):
        if self.model is None:
            world = World(world_entity(ecm))
            self.model = Model(world.model_by_name(ecm, "whoop"))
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

        if self.positions is not None:
            self.positions.append(self.state["position"])

    def advance(self, ticks):
        if not self.fixture.server().run(True, ticks, False):
            raise RuntimeError("Gazebo failed to advance")


def episode(request, output):
    seed, randomize = request["seed"], request["randomize"]
    rng = np.random.default_rng(seed)
    with tempfile.TemporaryDirectory(prefix="race-") as directory:
        path = Path(directory, "race.sdf")
        path.write_text(build_world(request["course"], rng, randomize, request.get("airframe")))
        fc = FlightController(directory, seed, randomize, request.get("betaflight"))
        try:
            world = WorldRunner(path)
            world.advance(1250)  # Gyro calibration and the FC arming grace period.
            for _ in range(12):
                fc.check()
                fc.sticks[4] = 1000
                world.advance(100)
                fc.sticks[4] = 2000
                world.advance(200)
                if fc.armed(world.state["timestamp"], require_all=True):
                    break
            else:
                raise RuntimeError("Betaflight failed to arm")
            fc.sticks[:] = channels(request["action"])
            world.initial = request["launch"]
            world.advance(2)
            print(
                json.dumps(dict(world.state, armed=True), allow_nan=False), file=output, flush=True
            )
            for line in sys.stdin:
                world.positions = []
                action = json.loads(line)
                fc.check()
                delay = int(rng.integers(0, 4)) if randomize else 0
                if delay:
                    world.advance(delay)
                fc.sticks[:] = channels(action)
                world.advance(PHYSICS_STEPS - delay)
                print(
                    json.dumps(
                        dict(
                            world.state,
                            positions=world.positions,
                            armed=fc.armed(world.state["timestamp"]),
                        ),
                        allow_nan=False,
                    ),
                    file=output,
                    flush=True,
                )
        finally:
            fc.close()


if __name__ == "__main__":
    # Gazebo plugins log from C++. Reserve the original stdout for JSON replies.
    with os.fdopen(os.dup(1), "w") as output:
        os.dup2(2, 1)
        episode(json.loads(input()), output)
