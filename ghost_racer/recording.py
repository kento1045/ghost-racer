"""Per-run camera recording and synchronized step log."""
from contextlib import ExitStack, contextmanager
from datetime import datetime
import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import subprocess

from imageio_ffmpeg import get_ffmpeg_exe

from sim_env.vision import HEIGHT, WIDTH


H264_OPTIONS = ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast", "-movflags", "+faststart"]


@contextmanager
def video_stream(path, stderr):
    cmd = [get_ffmpeg_exe(), "-nostdin", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{WIDTH}x{HEIGHT}", "-r", "60", "-i", "pipe:0", *H264_OPTIONS, str(path)]
    process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=stderr, start_new_session=True)
    try:
        yield process.stdin
    finally:
        try:
            process.stdin.close()
        finally:
            if process.wait():
                raise RuntimeError("H.264 録画に失敗しました。simulator.log を確認してください")


@contextmanager
def recording(args, root=None):
    root = root or Path(__file__).resolve().parents[1] / "runs/sim"
    directory = root / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8])
    directory.mkdir(parents=True)
    print(f"Simulation recording: {directory}", flush=True)
    manifest = dict(settings=vars(args), status="running", video_codec="h264", video_fps=60)
    path = directory / "run.json"

    def save():
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(manifest, indent=2, default=str) + "\n")
        temp.replace(path)

    save()
    try:
        with ExitStack() as files:
            steps = files.enter_context((directory / "steps.jsonl").open("w", buffering=1))
            stderr = files.enter_context((directory / "simulator.log").open("wb"))
            video = files.enter_context(video_stream(directory / "camera.mp4", stderr))
            yield SimpleNamespace(directory=directory, video=video, stderr=stderr, steps=steps, manifest=manifest)
        manifest["status"] = "completed"
    except KeyboardInterrupt:
        manifest["status"] = "interrupted"
        raise
    except BaseException as error:
        manifest.update(status="failed", error=str(error))
        raise
    finally:
        save()


def browser_video(source):
    """Cache a seekable H.264 copy of older mp4v recordings on first playback."""
    from tempfile import TemporaryDirectory

    target = source.with_name("camera.browser.mp4")
    if target.is_file() and not target.is_symlink():
        return target
    with TemporaryDirectory(dir=source.parent) as tmp:
        encoded = Path(tmp) / "camera.mp4"
        subprocess.run([get_ffmpeg_exe(), "-nostdin", "-v", "error", "-i", str(source),
                        *H264_OPTIONS, str(encoded)], check=True)
        encoded.replace(target)
    return target
