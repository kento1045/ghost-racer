"""Offline 60 Hz FPV camera. ENU world, FLU body, scalar-first quaternions."""
import argparse
from dataclasses import dataclass
from datetime import datetime
import io
import json
import math
from pathlib import Path
import subprocess

import numpy as np

FPS = 60
VIDEO_PREFIX = "analog_sim_"


def gate_rgb(course):
    rgb = course.get("gate_rgb", [21, 122, 198])
    if not isinstance(rgb, list) or len(rgb) != 3 or any(type(c) is not int or not 0 <= c <= 255 for c in rgb):
        raise ValueError("gate_rgb must contain three integers from 0 to 255")
    return tuple(rgb)


def _frame_count(duration):
    # Include the last partial frame, ignoring accumulated clock roundoff.
    return math.ceil(round(duration * FPS, 7))


class FlightLog:
    """Capture the initial state and each completed physics step, without OpenCV."""

    def __init__(self, course, model, tilt_deg, seed=42):
        self.metadata = json.dumps(dict(
            course=course, model=model, tilt_deg=tilt_deg, seed=seed, fps=FPS,
            clock="simulation seconds, paused while disarmed",
            control_channels=["roll", "pitch", "yaw", "throttle"],
            control_units="RC 1000-2000",
            timing="control[i] applies from control_time[i] to time[i+1]. "
                   "frame_time is the start of each rendered video frame."))
        self.rows = []
        self.arm_events = []

    def record_arm(self, time, armed):
        # Disarm and re-arm can share a timestamp while physics is paused.
        if not self.arm_events or self.arm_events[-1][1] != armed:
            self.arm_events.append((time, armed))

    def append(self, sim, throttle, *, control=None, armed=True, dropped_steps=0):
        if control is None:
            control = (1500, 1500, 1500, 1000 + 1000 * throttle)
        time = sim.get_time()
        self.record_arm(time, armed)
        self.rows.append((time, *sim.get_position(), *sim.get_quaternion(),
                          *sim.get_velocity(), *sim.get_angular_velocity(), throttle,
                          *control, armed, dropped_steps))

    def encode(self):
        data = np.asarray(self.rows)
        time = data[:, 0]
        events = np.asarray(self.arm_events)
        frames = _frame_count(time[-1] - time[0])
        stream = io.BytesIO()
        # Row zero is the initial pose. Each later row contains the command
        # applied at the preceding timestamp and the resulting telemetry.
        np.savez_compressed(stream, metadata=self.metadata, time=time, position=data[:, 1:4],
                            quaternion=data[:, 4:8], velocity=data[:, 8:11],
                            angular_velocity=data[:, 11:14], throttle=data[:, 14],
                            control_time=time[:-1], control=data[1:, 15:19],
                            armed=data[:, 19].astype(bool), dropped_steps=data[:, 20].astype(np.int64),
                            arm_time=events[:, 0], arm_state=events[:, 1].astype(bool),
                            frame_time=time[0] + np.arange(frames) / FPS)
        return stream.getvalue()


@dataclass
class Trajectory:
    time: np.ndarray
    position: np.ndarray
    quaternion: np.ndarray
    throttle: np.ndarray

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            trajectory = cls(data["time"], data["position"], data["quaternion"], data["throttle"])
            return trajectory, json.loads(data["metadata"].item())

    def __post_init__(self):
        n = len(self.time)
        for name, shape in (("time", (n,)), ("position", (n, 3)), ("quaternion", (n, 4)), ("throttle", (n,))):
            value = np.asarray(getattr(self, name), dtype=float)
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"Invalid {name}")
            setattr(self, name, value)
        if n < 2 or np.any(np.diff(self.time) <= 0):
            raise ValueError("Expected at least two strictly increasing timestamps")
        self.time = self.time - self.time[0]
        norms = np.linalg.norm(self.quaternion, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError("Zero quaternion")
        self.quaternion = self.quaternion / norms

    @property
    def frame_count(self):
        return _frame_count(self.time[-1])

    def sample(self, t):
        i = min(max(1, self.time.searchsorted(t)), len(self.time) - 1)
        a = np.clip((t - self.time[i-1]) / (self.time[i] - self.time[i-1]), 0, 1)
        p, r = self.position[i-1:i+1]
        q, s = self.quaternion[i-1:i+1]
        dot = q @ s
        if dot < 0:
            s, dot = -s, -dot
        if dot > .9995:
            orientation = q + a * (s - q)
        else:
            angle = math.acos(dot)
            orientation = math.sin((1-a)*angle)*q + math.sin(a*angle)*s
        return p + a*(r-p), orientation / np.linalg.norm(orientation), self.throttle[i]


def _gate_faces(course):
    import cv2
    color = gate_rgb(course)
    size = course["gate_size"]
    faces, colors = [], []
    for gate in course["gates"]:
        yaw, pitch, roll = np.deg2rad([gate[k] for k in ("yaw_deg", "pitch_deg", "roll_deg")])
        rot = np.eye(3)
        for axis in ([0., 0., yaw], [0., -pitch, 0.], [roll, 0., 0.]):
            rot = rot @ cv2.Rodrigues(np.array(axis))[0]

        def ring(key, side):
            w, h = np.array(size[key]) / 2
            x = side * size["depth"] / 2
            return np.array([[x,w,h], [x,-w,h], [x,-w,-h], [x,w,-h]]) @ rot.T + gate["center"]

        front, back, inner, rear = [ring(k, s) for k in ("outer", "opening") for s in (-1, 1)]
        for a, b in ((front, inner), (back, rear), (front, back), (inner, rear)):
            for i in range(4):
                faces.append([a[i-1], a[i], b[i], b[i-1]])
                colors.append(color)
    return np.array(faces).reshape(-1, 4, 3), colors


class FPVCamera:
    def __init__(self, course, tilt_deg, seed=42, width=640, height=480, samples=8,
                 exposure=1/120, noise=.08, interference=.12, color_bleed=.6, signal_quality=.96):
        import cv2
        if samples < 1 or not 0 <= exposure <= 1/FPS or min(width, height) < 2:
            raise ValueError("Invalid samples, exposure or resolution")
        if not all(0 <= v <= 1 for v in (noise, interference, color_bleed, signal_quality)):
            raise ValueError("Effect strengths must be in [0, 1]")
        self.seed, self.samples, self.exposure = seed, samples, exposure
        self.noise, self.interference = noise, interference
        self.bleed, self.loss = color_bleed, 1 - signal_quality
        self.width, self.height = width, height
        self.faces, self.colors = _gate_faces(course)
        # Match the manual camera's vertical field of view, optical axes and offset.
        c, s = np.cos(np.deg2rad(tilt_deg)), np.sin(np.deg2rad(tilt_deg))
        self.axes = np.array([[0, s, c], [-1, 0, 0], [0, -c, s]])
        self.focal = height / (2 * math.tan(math.pi / 3.4))
        self.center = np.array([width, height]) / 2
        self.sky = cv2.resize(np.uint8([[[69,105,138]], [[164,189,203]]]), (width, height))
        self.ground = np.full_like(self.sky, [60, 74, 70])
        self.x = (np.arange(width, dtype=np.float32) - width/2) / self.focal
        self.y = (np.arange(height, dtype=np.float32)[:, None] - height/2) / self.focal
        v = np.arange(-35, 36)
        edge = np.full_like(v, 35)
        lines = np.stack([np.column_stack((v, sign*edge, v*0)) for sign in (-1, 1)], axis=1)
        self.grid = np.concatenate((lines, lines[:, :, [1, 0, 2]]))

    def _draw(self, position, q):
        import cv2
        w, x, y, z = q
        skew = np.array([[0,-z,y], [z,0,-x], [-y,x,0]])
        rotation = np.eye(3) + 2 * (w*skew + skew @ skew)
        eye = position + rotation @ [.04, 0, .05]
        axes = rotation @ self.axes
        image = self.sky.copy()
        a, b, c = axes[2]
        ground = self.x*a + self.y*b + c < 0
        cv2.copyTo(self.ground, ground.view(np.uint8), image)

        def project(points):
            return np.rint(self.center + self.focal * points[..., :2] / points[..., 2:]).astype(np.int32)

        near = .04
        origin = np.floor(eye) * [1, 1, 0]
        lines = (self.grid + origin - eye) @ axes
        visible = np.flatnonzero(lines[:, :, 2].max(axis=1) >= near)
        lines = lines[visible]
        for j in (0, 1):
            mask = lines[:, j, 2] < near
            start = lines[mask, j]
            delta = lines[mask, 1-j] - start
            lines[mask, j] = start + delta * ((near-start[:, 2:]) / delta[:, 2:])
        major = (visible % 71 - 35 + origin[visible // 71]) % 5 == 0
        pixels = project(lines)
        for mask, color in ((~major, (82,100,94)), (major, (125,145,137))):
            cv2.polylines(image, list(pixels[mask]), False, color, 1, cv2.LINE_AA)

        faces = (self.faces - eye) @ axes
        depth = faces[:, :, 2]
        for i in depth.mean(axis=1).argsort()[::-1]:
            if depth[i].max() < near:
                continue
            face = faces[i]
            if depth[i].min() < near:
                clipped = []
                for j, end in enumerate(face):
                    start = face[j-1]
                    if (start[2] < near) != (end[2] < near):
                        clipped.append(start + (end-start)*((near-start[2])/(end[2]-start[2])))
                    if end[2] >= near:
                        clipped.append(end)
                face = np.array(clipped)
            cv2.fillConvexPoly(image, project(face), self.colors[i], cv2.LINE_AA)
        return image

    def _analog(self, rgb, throttle, index):
        import cv2
        rng = np.random.default_rng([self.seed, index])
        h, w = rgb.shape[:2]
        if self.bleed:
            yuv = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)
            chroma = yuv[:, :, 1:]
            low = cv2.resize(chroma, (max(1, w//4), h), interpolation=cv2.INTER_AREA)
            chroma[:] = cv2.addWeighted(chroma, 1-self.bleed, cv2.resize(low, (w, h)), self.bleed, 0)
            rgb = cv2.cvtColor(yuv, cv2.COLOR_YCrCb2RGB)
        shifts = np.rint(rng.normal(0, self.loss * w/80, h)).astype(int)
        for row in np.flatnonzero(shifts):
            rgb[row] = np.roll(rgb[row], shifts[row], axis=0)
        bands = rng.random((h, 1)) < .04
        delta = rng.standard_normal((h, w), dtype=np.float32) * (80*self.noise + 65*self.loss)
        delta += bands * (200*self.interference*throttle)
        return np.clip(rgb + delta[:, :, None], 0, 255).astype(np.uint8)

    def render(self, trajectory, frame_index):
        """Return a deterministic H x W x 3 uint8 RGB frame, in any request order."""
        if not 0 <= frame_index < trajectory.frame_count:
            raise IndexError(frame_index)
        count = self.samples if self.exposure else 1
        total = np.zeros(self.sky.shape, np.float32)
        for k in range(count):
            t = frame_index/FPS + self.exposure*(k+.5)/count
            position, q, throttle = trajectory.sample(t)
            total += self._draw(position, q)
        return self._analog(np.rint(total/count).astype(np.uint8), throttle, frame_index)

    def write_video(self, trajectory, output=None):
        import imageio_ffmpeg
        if output is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            output = Path.cwd() / f"{VIDEO_PREFIX}{timestamp}.mp4"
        cmd = [imageio_ffmpeg.get_ffmpeg_exe(), "-loglevel", "error", "-n", "-f", "rawvideo",
               "-pix_fmt", "rgb24", "-s", f"{self.width}x{self.height}", "-r", str(FPS),
               "-i", "-", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p", str(output)]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
            with process.stdin:
                for index in range(trajectory.frame_count):
                    process.stdin.write(self.render(trajectory, index).tobytes())
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, cmd)
        return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--exposure", type=float, default=1/120, help="Exposure in seconds")
    parser.add_argument("--noise", type=float, default=.08)
    parser.add_argument("--interference", type=float, default=.12)
    parser.add_argument("--color-bleed", type=float, default=.6)
    parser.add_argument("--signal-quality", type=float, default=.96)
    args = vars(parser.parse_args())
    trajectory, meta = Trajectory.load(args.pop("log"))
    camera = FPVCamera(meta["course"], meta["tilt_deg"], meta["seed"], **args)
    output = camera.write_video(trajectory)
    print(f"{output}  {trajectory.frame_count} frames at {FPS} fps")


if __name__ == "__main__":
    main()
