from contextlib import asynccontextmanager
from pathlib import Path

import plotly
from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from learning.config import SCHEMA, TrainingConfig, config_dict, load_config, parse_config, run_schema, save_config
from sim_env.client import ROOT
from web.jobs import Jobs

STATIC = Path(__file__).with_name("static")
jobs = Jobs(ROOT / "runs")


@asynccontextmanager
async def lifespan(app):
    yield
    monitor = jobs.stop()
    if monitor:
        monitor.join()


app = FastAPI(lifespan=lifespan)
app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
app.mount("/static", StaticFiles(directory=STATIC), name="static")


@app.middleware("http")
async def check_local_post(request: Request, call_next):
    if request.method == "POST":
        origin = request.headers.get("origin")
        if origin and origin != str(request.base_url).rstrip("/"):
            return JSONResponse({"error": "ローカル画面から実行してください"}, status_code=403)
        if request.headers.get("content-type", "").split(";")[0] != "application/json":
            return JSONResponse({"error": "JSONを指定してください"}, status_code=415)
        size = request.headers.get("content-length", "")
        if not size.isdecimal() or not 0 < int(size) <= 16384:
            return JSONResponse({"error": "リクエストサイズが不正です"}, status_code=400)
    return await call_next(request)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/favicon.ico", status_code=204, include_in_schema=False)
def favicon():
    return Response(status_code=204)


@app.get("/plotly.min.js")
def plotly_script():
    return FileResponse(Path(plotly.__file__).parent / "package_data/plotly.min.js",
                        media_type="text/javascript")


@app.get("/api/settings")
def settings():
    return SCHEMA


@app.get("/settings")
def config_editor():
    return FileResponse(STATIC / "settings.html")


@app.get("/api/configs")
def config_options():
    defaults = TrainingConfig(replays=jobs.output / "replays")
    return dict(files=sorted(p.name for p in jobs.configs.glob("*.json")),
                courses=[str(path.relative_to(ROOT)) for path in jobs.courses.values()],
                defaults=config_dict(defaults), run=run_schema(), schema=SCHEMA)


@app.get("/api/configs/{name}")
def read_profile(name: str):
    try:
        return config_dict(load_config(jobs.profile_path(name)))
    except FileNotFoundError:
        raise HTTPException(404, "設定が見つかりません")
    except ValueError as error:
        raise HTTPException(400, str(error)) from error


@app.post("/api/configs/{name}")
def save_profile(name: str, data: dict):
    try:
        config = parse_config(data)
        jobs.check_profile(config)
        save_config(jobs.profile_path(name), config)
    except ValueError as error:
        raise HTTPException(400, str(error)) from error
    return {"name": name}


@app.get("/api/status")
def status():
    return jobs.snapshot()


@app.post("/api/start")
def start(data: dict = Body(examples=[{"mode": "train", "config": "hairpin.json"}])):
    try:
        jobs.start(data)
    except ValueError as error:
        return JSONResponse({"error": str(error)}, status_code=400)
    except RuntimeError as error:
        return JSONResponse({"error": str(error)}, status_code=409)
    return jobs.snapshot()


@app.post("/api/stop")
def stop(data: dict = Body(examples=[{}])):
    jobs.stop()
    return jobs.snapshot()


def record_path(directory, name):
    path = directory / name
    if not path.resolve().is_relative_to(directory.resolve()) or path.suffix != ".json" or not path.is_file():
        raise HTTPException(404, "記録が見つかりません")
    return path


@app.get("/api/report/{name:path}")
def report(name: str):
    directory = jobs.output / "replays"
    if "/" not in name:  # Older clients use the bare report name.
        name = "reports/" + name
    path = record_path(directory, name)
    if path.parent.name != "reports":
        raise HTTPException(404, "評価結果が見つかりません")
    result = jobs.report(path)
    prefix = path.parent.parent.relative_to(directory)
    for run in result["results"]:
        run["replay"] = str(prefix / run["replay"])
    return result


@app.get("/api/replay/{name:path}")
def replay(name: str):
    return FileResponse(record_path(jobs.output / "replays", name))
