"""Team workbench. Mount only inside the authenticated team server."""

import asyncio
import hashlib
import json
import secrets
import sqlite3
import threading
import time
from contextlib import closing
from io import BytesIO
from math import gcd
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
import soundfile as sf
from fastapi import APIRouter, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from PIL import Image
from scipy.signal import resample_poly

from .config import DATA, PROCESSED, ROOT
from .features import open_image
from .inference import get_models

LAB = DATA / "team_lab"
KEY = Path.home() / ".local/share/biomatrix/trainer.key"
router = APIRouter()
lock = threading.Lock()
training = threading.Lock()
media = Literal["image", "audio"]
limit = 12 * 1024 * 1024


def db():
    LAB.mkdir(exist_ok=True, parents=True)
    con = sqlite3.connect(LAB / "team.db", timeout=15)
    con.row_factory = sqlite3.Row
    con.execute("""CREATE TABLE IF NOT EXISTS samples(
    id INTEGER PRIMARY KEY, digest TEXT UNIQUE, name TEXT, member TEXT,
    modality TEXT, purpose TEXT, dataset TEXT, expected TEXT, result TEXT,
    score REAL, correct INTEGER, size INTEGER, created TEXT DEFAULT CURRENT_TIMESTAMP)""")
    return con


def vocabulary():
    return json.loads((PROCESSED / "audit.json").read_text())["classes"]


@router.get("/")
def home():
    return FileResponse(ROOT / "dashboard/lab.html")


@router.get("/lab/state")
def state(request: Request):
    with closing(db()) as c:
        rows = [dict(r) for r in c.execute("select * from samples order by id desc limit 100")]
        groups = [
            dict(r)
            for r in c.execute(
                "select modality, purpose, dataset, count(*) n, sum(correct) hits, count(correct) scored from samples group by modality,purpose,dataset order by max(id) desc"
            )
        ]
    return {
        "member": request.state.member,
        "classes": vocabulary(),
        "rows": rows,
        "groups": groups,
        "run": latest(),
    }


def decode(raw, modality):
    try:
        if modality == "image":
            with Image.open(BytesIO(raw), formats=["JPEG", "PNG", "WEBP"]) as im:
                if im.width * im.height > 20000000:
                    raise ValueError()
            image = open_image(BytesIO(raw))
            image.thumbnail((1600, 1600))
            return image
        with sf.SoundFile(BytesIO(raw)) as f:
            if (
                f.format not in ("WAV", "FLAC", "MP3", "OGG")
                or f.channels > 2
                or not 8000 <= f.samplerate <= 96000
                or not 0 < len(f) <= 60 * f.samplerate
            ):
                raise ValueError()
            rate = f.samplerate
            data = f.read(dtype="float32", always_2d=True).mean(axis=1)
        if not len(data) or not np.isfinite(data).all():
            raise ValueError()
        d = gcd(rate, 32000)
        return resample_poly(data, 32000 // d, rate // d)
    except (OSError, ValueError, RuntimeError, Image.DecompressionBombError) as e:
        raise HTTPException(
            422,
            "Invalid file. Use JPG, PNG, WebP up to 20 MP or mono/stereo WAV, FLAC, MP3 or OGG up to 60 seconds.",
        ) from e


@router.post("/lab/sample")
def sample(
    request: Request,
    file: UploadFile,
    modality: Annotated[media, Form()],
    purpose: Literal["test", "train"] = Form(),
    dataset: str = Form(min_length=1, max_length=64),
    expected: str = Form(max_length=120),
):
    dataset = dataset.strip()
    choices = vocabulary()[modality] + ["noise"]
    if purpose == "test":
        choices += ["unknown", "ambiguous", "unscored"]
    if not dataset or expected not in choices:
        raise HTTPException(422, "Check dataset name and label.")
    raw = file.file.read(limit + 1)
    if len(raw) > limit:
        raise HTTPException(413, "12 MB maximum per file.")
    digest = hashlib.sha256(raw).hexdigest()
    with lock, closing(db()) as c:
        if c.execute("select 1 from samples where digest=?", (digest,)).fetchone():
            raise HTTPException(409, "Already saved. The same file cannot enter another split.")
        if (
            c.execute("select coalesce(sum(size),0) from samples").fetchone()[0] + len(raw)
            > 1024**3
        ):
            raise HTTPException(413, "Team storage full (1 GiB).")
        obj = decode(raw, modality)
        result = score = correct = None
        if purpose == "test":
            model = get_models()
            ev = model.analyze_image(obj) if modality == "image" else model.analyze_audio(obj)
            result = ev.classification
            if result == "known" and ev.candidates:
                result = ev.candidates[0].species
            score = round(float(ev.confidence), 4)
            if expected != "unscored":
                correct = int(result == expected)
        (LAB / digest).write_bytes(raw)
        item = c.execute(
            "insert into samples(digest,name,member,modality,purpose,dataset,expected,result,score,correct,size) values(?,?,?,?,?,?,?,?,?,?,?)",
            (
                digest,
                Path(file.filename or "upload").name[:120],
                request.state.member,
                modality,
                purpose,
                dataset,
                expected,
                result,
                score,
                correct,
                len(raw),
            ),
        )
        c.commit()
        return {"id": item.lastrowid, "result": result, "correct": correct}


def latest():
    report = LAB / "latest.json"
    if not report.exists():
        return None
    run = json.loads(report.read_text())
    if (
        not training.locked()
        and run["status"] != "Completed"
        and not run["status"].startswith("Failed")
    ):
        run["status"] = "Interrupted"
    return run


@router.get("/lab/live")
def live():
    from fastapi.responses import StreamingResponse

    async def events():
        previous = None
        last = 0
        while True:
            run = latest()
            if previous != run:
                yield "data: " + json.dumps(run) + "\n\n"
                previous = run
                last = time.monotonic()
            elif time.monotonic() - last > 15:
                yield ": keepalive\n\n"
                last = time.monotonic()
            await asyncio.sleep(0.15 if training.locked() else 2)

    return StreamingResponse(
        events(), media_type="text/event-stream", headers={"X-Accel-Buffering": "no"}
    )


def publish(run):
    tmp = LAB / "latest.tmp"
    tmp.write_text(json.dumps(run, allow_nan=False))
    tmp.replace(LAB / "latest.json")


def worker(run, extras):
    import logging

    started = time.monotonic()

    def update(**changes):
        run.update(changes, seconds=round(time.monotonic() - started, 2))
        publish(run)

    try:
        from .lab_train import fit

        fit(run, extras, update)
        update(status="Completed")
    except Exception:
        logging.getLogger(__name__).exception("Team training failed")
        update(status="Failed — check server log")
    finally:
        training.release()


@router.post("/lab/start")
def start(
    request: Request,
    modality: Annotated[media, Form()],
    dataset: str = Form("", max_length=64),
    epochs: int = Form(ge=1, le=50),
):
    if (
        not KEY.exists()
        or not secrets.compare_digest(
            request.headers.get("x-trainer", "").encode(), KEY.read_bytes().strip()
        )
        or not KEY.read_bytes().strip()
    ):
        raise HTTPException(403, "Training requires the private trainer key.")
    with closing(db()) as c:
        extras = [
            dict(r)
            for r in c.execute(
                "select * from samples where purpose='train' and modality=? and dataset=? order by id",
                (modality, dataset),
            )
        ]
    if dataset and not extras:
        raise HTTPException(422, "No matching training data.")
    if not training.acquire(False):
        raise HTTPException(409, "Training already running.")
    run = {
        "id": secrets.token_hex(8),
        "modality": modality,
        "dataset": dataset,
        "epochs": epochs,
        "status": "Preparing",
        "history": [],
        "seconds": 0,
    }
    try:
        publish(run)
        threading.Thread(target=worker, args=(run, extras), daemon=True).start()
    except Exception:
        training.release()
        raise
    return {"id": run["id"]}


def attach(app):
    app.include_router(router)

    @app.get("/explore")
    def explore():
        from .api import index

        return index()

    @app.middleware("http")
    async def size_limit(request, call_next):
        from fastapi.responses import Response

        if request.method == "POST" and request.url.path.startswith("/lab/"):
            n = request.headers.get("content-length", "")
            if not n.isdigit() or int(n) > limit + 16384:
                return Response(status_code=413)
        return await call_next(request)
