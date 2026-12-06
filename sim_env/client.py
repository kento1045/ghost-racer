"""A training-owned container with a persistent Gazebo world and flight controller."""
import json
from pathlib import Path
import select
import subprocess
from uuid import uuid4

import numpy as np

from sim_env.vision import HEIGHT, WIDTH

ROOT = Path(__file__).resolve().parents[1]


class Simulator:
    def __init__(self, stderr=None):
        self.stderr = stderr
        self.process = None
        self.name = f"ghost-racer-{uuid4().hex}"

    def reset(self, **episode):
        if self.process is None:
            self.process = subprocess.Popen(
                ["docker", "compose", "-f", str(ROOT / "sim_env/compose.yaml"), "run", "--rm", "--no-deps", "--name", self.name, "-T", "sim"],
                cwd=ROOT,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self.stderr,
                # The host handles terminal Ctrl+C, finalizes the recording and
                # closes stdin to let the worker exit and Compose remove it.
                start_new_session=True,
            )
        return self._exchange(dict(reset=episode), timeout=120)

    def _exchange(self, value, timeout):
        try:
            self.process.stdin.write((json.dumps(value, allow_nan=False) + "\n").encode())
            self.process.stdin.flush()
            if not select.select([self.process.stdout], [], [], timeout)[0]:
                raise TimeoutError("Gazebo/Betaflight response timed out")
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError("Simulator exited before returning a state. See its stderr.")
            sample = json.loads(line)
            for frame in sample.get("frames", []):
                if frame["size"] != WIDTH * HEIGHT * 3:
                    raise ValueError("Unexpected RGB frame size")
                raw = self.process.stdout.read(frame["size"])
                if len(raw) != frame["size"]:
                    raise EOFError("Truncated camera frame")
                frame["rgb"] = np.frombuffer(raw, np.uint8).reshape(HEIGHT, WIDTH, 3)
            return sample
        except BaseException:
            self.close()
            raise

    def step(self, action):
        return self._exchange(action.tolist(), timeout=10)

    def close(self):
        if self.process is None:
            return
        try:
            self.process.stdin.close()
        except BrokenPipeError:
            pass
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            # EOF normally releases the FC and world. Stop this episode explicitly
            # when the native simulator is stuck inside a physics tick.
            try:
                subprocess.run(
                    ["docker", "stop", "-t", "1", self.name],
                    timeout=10,
                    stdout=subprocess.DEVNULL,
                    check=False,
                )
            finally:
                self.process.kill()
                self.process.wait()
        finally:
            self.process.stdout.close()
            self.process = None
