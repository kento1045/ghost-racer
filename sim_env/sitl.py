"""UDP exchange between Gazebo, the Betaflight ACRO controller and the sticks."""
from collections import deque
from multiprocessing import Array, Pipe, Process
from pathlib import Path
import os
import select
import signal
import shlex
import socket
import struct
import subprocess
import sys
import time

import numpy as np

CONFIG = Path(__file__).with_name("sitl.cli")
MOTORS = struct.Struct("<4f")
NEUTRAL = (1500, 1500, 1000, 1500, 1000)


def channels(action):
    roll, pitch, yaw, throttle = action
    return (
        round(1500 + 500 * roll),
        round(1500 + 500 * pitch),
        round(1000 + 1000 * throttle),
        round(1500 + 500 * yaw),
        2000,
    )


def udp(address):
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(address)
    return sock


class EpisodeNoise:
    def __init__(self, seed, randomize):
        self.rng = np.random.default_rng(seed)
        self.randomize = randomize
        delay = int(self.rng.integers(1, 4)) if randomize else 0
        self.history = deque(maxlen=1 + delay)
        self.speed_scale = self.rng.uniform(0.95, 1.05) if randomize else 1.0
        self.battery = 1.0

    def sensor(self, packet):
        if not self.randomize:
            return packet
        # Only perturb the FC's six sensor channels. Keep its clock and GPS.
        sample = np.array(struct.unpack_from("<6d", packet, 8))
        sample += self.rng.normal(0.0, [0.002] * 3 + [0.02] * 3)
        self.history.append(struct.pack("<6d", *sample))
        return packet[:8] + self.history[0] + packet[56:]

    def motors(self, motor):
        if not self.randomize:
            return motor
        speeds = np.array(MOTORS.unpack(motor))
        self.battery = max(0.9, self.battery - 0.000001 * np.mean(np.abs(speeds)))
        return MOTORS.pack(*(speeds * self.speed_scale * self.battery))


def exchange(sticks, pwm_state, control):
    with udp(("127.0.0.1", 9003)) as fdm, udp(("127.0.0.2", 9002)) as commands, udp(
        ("127.0.0.2", 9001)
    ) as pwm, socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as radio:
        motor = bytes(MOTORS.size)
        last_sensor = last_rc = sim_time = 0.0
        noise = EpisodeNoise(0, False)
        resetting = False
        while True:
            if control.poll():
                seed, randomize, resetting = control.recv()
                noise = EpisodeNoise(seed, randomize)
                for sock in (fdm, commands, pwm):
                    while select.select([sock], [], [], 0)[0]:
                        sock.recv(2048)
                motor = bytes(MOTORS.size)
                pwm_state[:] = -1.0, 0.0, 0.0
                if resetting:
                    fdm.sendto(b"GRRESET", ("127.0.0.2", 9003))
                else:
                    control.send(True)
            readable, _, _ = select.select([fdm, commands, pwm], [], [], 0.01)
            now = time.monotonic()
            if now - last_rc >= 0.01 or fdm in readable:
                packet = struct.pack("<d16H", now, *sticks[:], *([1000] * 11))
                radio.sendto(packet, ("127.0.0.1", 9004))
                last_rc = now
            if pwm in readable:
                raw = pwm.recv(256)
                if resetting and raw in (b"GRREADY", b"GRERROR"):
                    control.send(raw == b"GRREADY")
                    resetting = False
                if len(raw) == 68 and struct.unpack_from("<H", raw)[0] == 4:
                    motors = struct.unpack_from("<4f", raw, 4)
                    pwm_state[:] = sim_time, min(motors), max(motors)
            if commands in readable:
                current = commands.recv(256)
                if len(current) == MOTORS.size:
                    motor = current
            if fdm in readable:
                packet = fdm.recv(2048)
                sim_time = struct.unpack_from("<d", packet)[0]
                fdm.sendto(noise.sensor(packet), ("127.0.0.2", 9003))
                if select.select([commands], [], [], 0.006)[0]:
                    current = commands.recv(256)
                    if len(current) == MOTORS.size:
                        motor = current
                commands.sendto(noise.motors(motor), ("127.0.0.1", 9002))
                last_sensor = now
            elif now - last_sensor > 0.2:
                commands.sendto(motor, ("127.0.0.1", 9002))
                last_sensor = now


def flight_config(directory, settings):
    if not settings:
        return CONFIG
    # CLI stores ACTUAL rates in tens of degrees/second. Make one private
    # profile per world, retaining all arming and simulator defaults.
    overrides = {}
    for axis in ("roll", "pitch", "yaw"):
        for key in (f"{axis}_rc_rate", f"{axis}_srate", f"{axis}_expo", f"p_{axis}", f"i_{axis}"):
            value = settings[key]
            overrides[key] = value // 10 if key.endswith(("_rc_rate", "_srate")) else value
    lines = [line for line in CONFIG.read_text().splitlines()
             if not (line.startswith("set ") and line.split()[1] in overrides)]
    lines.extend(f"set {key} = {value}" for key, value in overrides.items())
    path = Path(directory, "flight.cli")
    path.write_text("\n".join(lines) + "\n")
    return path


class FlightController:
    def __init__(self, directory, seed, randomize, settings=None):
        binary = os.environ.get("SITL_BINARY", "betaflight-sitl")
        config = subprocess.run(
            [binary, "--config", str(flight_config(directory, settings))],
            cwd=directory,
            capture_output=True,
            text=True,
            timeout=45,
        )
        if config.returncode or "EEPROM saved" not in config.stdout:
            raise RuntimeError(f"Betaflight configuration failed: {config.stdout[-1000:]}")
        self.sticks = Array("i", NEUTRAL)
        self.pwm = Array("d", (-1.0, 0.0, 0.0))
        self.control, child = Pipe()
        self.link = Process(
            target=exchange, args=(self.sticks, self.pwm, child), daemon=True
        )
        cpu = min(os.sched_getaffinity(0))
        command = shlex.join(["taskset", "-c", str(cpu), binary, "--ip", "127.0.0.2"])
        self.fc = subprocess.Popen(
            ["script", "-qefc", "exec " + command, "/dev/null"],
            cwd=directory,
            stdin=subprocess.DEVNULL,
            stdout=sys.stderr,
            start_new_session=True,
        )
        self.link.start()
        child.close()
        try:
            self.reset_noise(seed, randomize)
        except BaseException:
            self.close()
            raise

    def reset_noise(self, seed, randomize, *, reset_fc=False):
        self.check()
        self.control.send((seed, randomize, reset_fc))
        if not self.control.poll(5) or self.control.recv() is not True:
            raise RuntimeError("Betaflight episode reset failed or timed out")

    def check(self):
        if self.fc.poll() is not None or not self.link.is_alive():
            raise RuntimeError("Betaflight or its UDP bridge stopped")

    def armed(self, sim_time, *, require_all=False):
        timestamp, lowest, highest = self.pwm[:]
        return 0 <= sim_time - timestamp < 0.25 and (lowest if require_all else highest) > 1010

    def disarmed(self, sim_time):
        timestamp, _, highest = self.pwm[:]
        return 0 <= sim_time - timestamp < 0.25 and highest <= 1000

    def close(self):
        self.sticks[:] = NEUTRAL
        self.link.terminate()
        self.link.join()
        self.control.close()
        if self.fc.poll() is None:
            os.killpg(self.fc.pid, signal.SIGTERM)
            try:
                self.fc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                os.killpg(self.fc.pid, signal.SIGKILL)
                self.fc.wait()
