"""Capture Gazebo transport samples and release them on the simulation clock."""
from collections import deque
from threading import Lock

from gz.msgs10.image_pb2 import Image
from gz.msgs10.imu_pb2 import IMU
import numpy as np

from sim_env.vision import AnalogVideo, HEIGHT, WIDTH


class Sensors:
    def __init__(self, node):
        self.lock = Lock()
        self.begin = float("inf")
        self.imu_count = 0
        self.images, self.imus = deque(), deque()
        node.subscribe(Image, "/whoop/image", self.image)
        node.subscribe(IMU, "/whoop/imu", self.imu)

    def reset(self, now, strength, seed, labels, delays):
        with self.lock:
            self.images.clear()
            self.imus.clear()
            self.begin = now
            self.video = AnalogVideo(strength, seed)
            self.total = np.zeros(6)
            self.duration = 0.0
            self.last_imu = now
            self.labels = labels
            self.delays = delays
            self.sequence = self.imu_count = 0

    @staticmethod
    def timestamp(message):
        stamp = message.header.stamp
        return stamp.sec + stamp.nsec * 1e-9

    def image(self, message):
        t = self.timestamp(message)
        with self.lock:
            if t <= self.begin + 1e-9:
                return
            rgb = np.frombuffer(message.data, np.uint8).reshape(HEIGHT, WIDTH, 3)
            rgb, shifts = self.video.apply(rgb)
            self.sequence += 1
            frame = dict(timestamp=t, sequence=self.sequence, size=rgb.nbytes)
            if self.labels:
                frame["shifts"] = shifts.tolist()
            self.images.append((frame, rgb.tobytes()))

    def imu(self, message):
        t = self.timestamp(message)
        with self.lock:
            if t <= self.begin + 1e-9 or t <= self.last_imu:
                return
            # Integrate the FRD sensor samples over the radio interval. Picking one
            # 500 Hz reading at 45 Hz can erase impulses during abrupt manoeuvres.
            a, g = message.linear_acceleration, message.angular_velocity
            dt = t - self.last_imu
            self.last_imu = t
            self.total += np.array([a.x, a.y, a.z, g.x, g.y, g.z]) * dt
            self.duration += dt
            if t < self.begin + (self.imu_count + 1) / 45 - 1e-9:
                return
            self.imu_count = int((t - self.begin + 1e-9) * 45)
            average = self.total / self.duration
            self.imus.append(dict(timestamp=t, acceleration=average[:3].tolist(), gyro=average[3:].tolist()))
            self.total.fill(0)
            self.duration = 0.0

    def receive(self, now):
        frames, payloads, imus = [], [], []
        with self.lock:
            while self.images and self.images[0][0]["timestamp"] + self.delays["camera"] <= now + 1e-9:
                frame, payload = self.images.popleft()
                frames.append(frame)
                payloads.append(payload)
            while self.imus and self.imus[0]["timestamp"] + self.delays["telemetry"] <= now + 1e-9:
                imus.append(self.imus.popleft())
        return dict(frames=frames, imu=imus, _payloads=payloads)
