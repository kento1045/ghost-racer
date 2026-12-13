"""Local checkpoint viewer. Run with python -m uvicorn web.evaluation.app:app."""
import hashlib
import json
from datetime import datetime
from pathlib import Path
from threading import Lock
from urllib.request import urlopen

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from plotly.offline import get_plotlyjs
from pydantic import BaseModel

from evaluate_checkpoint import evaluate

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "models"
RESULTS = ROOT / "runs/evaluation"
app = FastAPI()
busy = Lock()


def catalog():
    models = [p for p in MODELS.rglob("*.zip") if (p.parent / "options.json").is_file()]
    models.sort(key=lambda p: (p.parent, -int(p.stem) if p.stem.isdecimal() else 0, p.name))
    courses = []
    for folder in (MODELS, ROOT / "sim_env"):
        for p in folder.rglob("*.json"):
            try:
                if {"arena", "gates", "gate_size"} <= json.loads(p.read_text()).keys():
                    courses.append(p)
            except (ValueError, AttributeError, OSError):
                continue
    return dict(models=[str(p.relative_to(ROOT)) for p in models],
                courses=sorted(str(p.relative_to(ROOT)) for p in courses),
                results=sorted((p.name for p in RESULTS.glob("*.json")), reverse=True))


@app.get("/catalog")
def choices():
    return catalog()


class Selection(BaseModel):
    model: str
    course: str


@app.post("/evaluate")
def run(selection: Selection):
    if not busy.acquire(blocking=False):
        raise HTTPException(409, "別の評価を実行中です")
    try:
        items = catalog()
        if selection.model not in items["models"] or selection.course not in items["courses"]:
            raise HTTPException(400, "モデルまたはコースが見つかりません")
        course = ROOT / selection.course
        result = evaluate(ROOT / selection.model, course, record=True)
        result.update(checkpoint=selection.model, course=selection.course,
                      layout=json.loads(course.read_text()))
        RESULTS.mkdir(parents=True, exist_ok=True)
        path = RESULTS / datetime.now().strftime("%Y%m%d-%H%M%S-%f.json")
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(result, allow_nan=False, separators=(",", ":")))
        temp.replace(path)
        return path.name
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(422, f"評価に失敗しました。{exc}") from exc
    finally:
        busy.release()


@app.get("/results/{name}")
def saved(name: str):
    if name not in catalog()["results"]:
        raise HTTPException(404)
    return FileResponse(RESULTS / name)


@app.get("/plotly.js")
def plotly():
    return Response(get_plotlyjs(), media_type="text/javascript")


# Cache pinned Three.js modules locally after the first request.
MODULES = {
    "three.js": ("build/three.module.min.js", "3e690ac7d180b0aadf0891bea39eec643e29e2d3e75c99b18689518665f69ba6"),
    "orbit.js": ("examples/jsm/controls/OrbitControls.js", "5a44a9e86a2a0fb11933eed69bc2cd33c76a496854c1aed6ed776efa87d7b064"),
}


@app.get("/modules/{name}")
def module(name: str):
    if name not in MODULES:
        raise HTTPException(404)
    path, digest = MODULES[name]
    cache = RESULTS / "modules" / name
    data = cache.read_bytes() if cache.exists() else b""
    if hashlib.sha256(data).hexdigest() != digest:
        with urlopen("https://cdn.jsdelivr.net/npm/three@0.160.0/" + path, timeout=15) as src:
            data = src.read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise HTTPException(502)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_bytes(data)
    return Response(data, media_type="text/javascript")


app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True))
