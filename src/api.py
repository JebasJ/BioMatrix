"""FastAPI application for the biodiversity discovery dashboard."""

import json
import os
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from .adaption_explain import explain as adaption_explain
from .config import (
    DASHBOARD,
    MODELS,
    PROCESSED,
    PRODUCTION_AUDIO,
    ROOT,
    WINDOW_SECONDS,
    vision_metrics_path,
    vision_version,
)
from .context_checks import WEATHER_BOUNDS
from .ecology import overview
from .features import decode_audio, open_image, spectrogram
from .inference import get_models
from .investigation import investigate, sensor_report
from .multi_evidence import (
    MAX_MULTI_FILES,
    FileEvidence,
    build_multi_summary,
    counted,
    file_breakdown,
    known_species_conflict,
    pool_modality_evidence,
)
from .prepare import load_manifest
from .schemas import Modality, ModalityEvidence

app = FastAPI(title="Beyond the Canopy", version="0.1.0")
app.mount("/static", StaticFiles(directory=DASHBOARD), name="static")


def read_json(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def discovery_path(shared=False):
    name = "shared_neighbors.json" if shared else "discovery.json"
    active = MODELS / "audio_production" / name
    if active.is_file():
        return active
    return MODELS / "discovery_experiment" / name if shared else MODELS / name


def media_root():
    value = os.getenv("BIOMATRIX_MEDIA_ROOT", "").strip()
    return Path(value) if value else None


def _manifest_source():
    local = PROCESSED / "manifest.jsonl"
    if local.is_file():
        return ROOT, local
    mr = media_root()
    if mr and (mr / "manifest.jsonl").is_file():
        return mr, mr / "manifest.jsonl"
    return None


@lru_cache(maxsize=1)
def manifest_map():
    source = _manifest_source()
    return {item.id: item for item in load_manifest(source[1])} if source else {}


def sample_path(item):
    source = _manifest_source()
    if source is None or not item.path or Path(item.path).is_absolute():
        raise HTTPException(404, "Observation media not found")
    base = source[0].resolve()
    path = (base / item.path).resolve()
    if not path.is_relative_to(base) or not path.is_file():
        raise HTTPException(404, "Observation media not found")
    return path


def get_sample(identifier, modality=None):
    item = manifest_map().get(identifier)
    if item is None or (modality and item.modality != modality):
        raise HTTPException(404, "Observation not found")
    return item


def sample_audio(item):
    samples = decode_audio(
        sample_path(item),
        max_seconds=item.offset + WINDOW_SECONDS + 1,
        sample_rate_target=32000,
    )
    start = int(item.offset * 32000)
    end = start + int((item.duration or WINDOW_SECONDS) * 32000)
    clip = samples[start:end]
    if not len(clip):
        raise ValueError("Audio sample is empty")
    return clip


def preview_signal(samples, window_start=0):
    from scipy.signal import resample_poly

    mono = resample_poly(samples, 1, 2).astype(np.float32)
    wave = []
    for chunk in np.array_split(mono, min(350, len(mono))):
        wave.append([round(float(chunk.min()), 4), round(float(chunk.max()), 4)])
    # Keep the full waveform and center the spectrogram on the reviewed interval.
    spec = spectrogram(mono[round(window_start * 16000) :])
    columns = np.linspace(0, spec.shape[1] - 1, min(150, spec.shape[1]), dtype=int)
    return {
        "waveform": wave,
        "spectrogram": np.round(spec[:, columns], 3).tolist(),
        "duration_seconds": len(samples) / 32000,
        "spectrogram_start_seconds": window_start,
        "spectrogram_duration_seconds": min(len(samples) / 32000 - window_start, WINDOW_SECONDS),
        "sample_rate": 32000,
    }


@app.get("/")
def index():
    return FileResponse(DASHBOARD / "index.html")


@app.middleware("http")
async def serve_frontend_dist(request: Request, call_next):
    if os.getenv("BIOMATRIX_SERVE_FRONTEND_DIST") != "1" or request.method not in ("GET", "HEAD"):
        return await call_next(request)

    path = request.scope["path"]
    parts = path.lstrip("/").split("/")
    if parts[0] in {"api", "static", "docs", "openapi.json", "redoc"}:
        return await call_next(request)

    dist = (ROOT / "frontend/dist").resolve()
    index_file = dist / "index.html"
    if not index_file.is_file():
        return await call_next(request)
    if ".." in parts or "\\" in path or "\x00" in path:
        return JSONResponse({"detail": "Not Found"}, status_code=404)

    try:
        requested = dist.joinpath(*parts).resolve()
        if requested.is_relative_to(dist):
            if requested.is_file():
                return FileResponse(requested)
            if not Path(path).suffix and index_file.resolve().is_relative_to(dist):
                return FileResponse(index_file)
    except (OSError, RuntimeError):
        pass
    return JSONResponse({"detail": "Not Found"}, status_code=404)


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "audio_ready": (MODELS / "audio.pt").exists(),
        "birdnet_ready": (MODELS / "birdnet_transfer.joblib").exists(),
        "audio_policy": PRODUCTION_AUDIO,
        "audio_reference_bank_ready": (MODELS / "audio_rank/references.npz").is_file(),
        "vision_ready": (MODELS / "vision.joblib").exists(),
        "adaption": read_json(MODELS / "adaption_run.json", {}),
    }


@app.get("/api/ghost-population")
def ghost_population():
    folder = MODELS / "ghost_population"
    report = read_json(folder / "summary.json")
    plans = read_json(folder / "field_plan.json")
    if not report or not plans:
        raise HTTPException(503, "Run python -m src.ghost_population to prepare local results")
    return {**report, "field_plan": plans}


@app.get("/api/summary")
def summary():
    audit = read_json(PROCESSED / "audit.json", {})
    audio = read_json(MODELS / "birdnet_metrics.json") or read_json(
        MODELS / "audio_metrics.json", {}
    )
    vision_choice = read_json(MODELS / "vision_selection.json", {"prefix": "vision"})["prefix"]
    vision = read_json(vision_metrics_path(vision_choice), {})
    discovery = read_json(discovery_path(), {})
    production = read_json(MODELS / "audio_production/metrics.json", {})
    return {
        "ghost_population_ready": all(
            (MODELS / "ghost_population" / f).is_file() for f in ("summary.json", "field_plan.json")
        ),
        "audit": audit,
        "audio": {
            "policy": PRODUCTION_AUDIO,
            "classes": audio.get("classes", []),
            "test": production.get("original", {}).get(PRODUCTION_AUDIO, {}),
        },
        "audio_legacy_birdnet": audio,
        "audio_policy": PRODUCTION_AUDIO,
        "audio_production": production,
        "audio_baseline": read_json(MODELS / "audio_metrics.json", {}),
        "vision": vision,
        "vision_class_count": len(vision.get("classes", [])),
        "audio_local_class_count": len(audio.get("classes", [])),
        "pretrained_global_vocab": {
            "birdnet": 11725, "perch_v2": 14795, "bioclip2_atlas": 178,
            "animalclap_enabled": os.getenv("BIOMATRIX_ENABLE_ANIMALCLAP") == "1",
        },
        "vision_version": vision_version() if vision_choice == "bioclip2" else vision_choice,
        "vision_baseline": read_json(MODELS / "vision_metrics.json", {}),
        "cluster_count": len(discovery.get("clusters", [])),
        "shared_neighbors_ready": discovery_path(shared=True).is_file(),
        "investigation_count": len(discovery.get("queue", [])),
        "adaption": read_json(MODELS / "adaption_run.json", {}),
        "adaption_evaluation": read_json(MODELS / "adaption_evaluation.json", {}),
        "application_evaluation": read_json(MODELS / "application_evaluation.json", {}),
        "audio_production_application": read_json(MODELS / "audio_production/application.json", {}),
        "data_inventory": {
            "annotated_soundscapes": 60
            + len(
                read_json(ROOT / "data/Western_Ghats/supplemental_selection.json", {}).get(
                    "filenames", []
                )
            ),
            "unlabelled_soundscapes": 12,
            "wildlife_images": 2100,
            "environmental_recordings": 2000,
            "occurrence_records": 3000,
            "weather_days": 946,
        },
    }


@app.get("/api/samples")
def samples(modality: str | None = None, kind: str | None = None, limit: int = 24):
    pool = [
        item
        for item in manifest_map().values()
        if item.split == "test"
        and (not modality or item.modality == modality)
        and (not kind or item.kind == kind)
    ]
    # Spread examples across groups and reference labels so the catalog is navigable.
    groups = set()
    labels = set()
    selected = []
    remaining = []
    for item in pool:
        label = (item.modality, tuple(item.labels), item.kind)
        if item.group_id not in groups and label not in labels:
            selected.append(item)
            groups.add(item.group_id)
            labels.add(label)
        else:
            remaining.append(item)
    selected += remaining
    return [item.model_dump(exclude={"path"}) for item in selected[: max(1, min(limit, 200))]]


@app.get("/api/sample/{identifier:path}")
def sample(identifier: str):
    return get_sample(identifier).model_dump(exclude={"path"})


@app.get("/api/media/{identifier:path}")
def media(identifier: str):
    item = get_sample(identifier)
    if item.modality == "image":
        return FileResponse(sample_path(item), media_type="image/jpeg")
    buffer = BytesIO()
    sf.write(buffer, sample_audio(item), 32000, format="WAV")
    buffer.seek(0)
    return StreamingResponse(buffer, media_type="audio/wav")


@app.get("/api/discovery")
def discovery(shared_neighbors: bool = False):
    if shared_neighbors:
        report = read_json(discovery_path(shared=True))
        if report is None:
            raise HTTPException(404, "Run src.discovery --production --shared-neighbors first")
        return report
    return read_json(
        discovery_path(),
        {"points": [], "clusters": [], "queue": [], "metrics": []},
    )


@app.get("/api/ecology")
def ecology():
    return overview()


async def save_upload(file: UploadFile, directory: Path, stem: str):
    suffix = Path(file.filename or "").suffix[:10]
    path = directory / (stem + suffix)
    size = 0
    with path.open("wb") as output:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > 35 * 1024 * 1024:
                raise HTTPException(413, "Upload limit is 35 MB per file")
            output.write(chunk)
    if not size:
        raise HTTPException(400, "Empty upload")
    return path


def _parse_context_weather(raw: str | None) -> dict | None:
    if raw is None:
        return None
    try:
        payload = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise HTTPException(422, "context_weather must be a JSON object") from exc
    if not isinstance(payload, dict):
        raise HTTPException(422, "context_weather must be a JSON object")

    weather = {}
    for field, (minimum, maximum) in WEATHER_BOUNDS.items():
        value = payload.get(field)
        if value is None:
            continue
        if type(value) not in (float, int) or not minimum <= value <= maximum:
            raise HTTPException(422, f"Invalid context_weather {field}")
        weather[field] = value
    if not weather:
        return None
    source = payload.get("source")
    if isinstance(source, str) and source.strip():
        weather["source"] = " ".join(source.split())[:80]
    return weather


@app.post("/api/analyze")
async def analyze(
    audio: Annotated[UploadFile | None, File()] = None,
    image: Annotated[UploadFile | None, File()] = None,
    audio_sample: Annotated[str | None, Form()] = None,
    image_sample: Annotated[str | None, Form()] = None,
    latitude: Annotated[float | None, Form()] = None,
    longitude: Annotated[float | None, Form()] = None,
    timestamp: Annotated[str | None, Form()] = None,
    context_weather: Annotated[str | None, Form()] = None,
    use_pretrained_global: Annotated[bool, Form()] = True,
    use_adaption: Annotated[bool, Form()] = True,
    sensitivity: Annotated[bool, Form()] = False,
):
    if not any((audio, image, audio_sample, image_sample)):
        raise HTTPException(400, "Choose an audio recording or image")
    if latitude is not None and not -90 <= latitude <= 90:
        raise HTTPException(422, "Invalid latitude")
    if longitude is not None and not -180 <= longitude <= 180:
        raise HTTPException(422, "Invalid longitude")
    if audio and audio_sample or image and image_sample:
        raise HTTPException(400, "Choose one source per modality")
    weather = _parse_context_weather(context_weather)
    try:
        models = await run_in_threadpool(get_models)
        evidence = []
        visualization = None
        signal = picture = None
        selected = []
        with TemporaryDirectory(prefix="canopy-observation-") as tmp:
            temp = Path(tmp)
            if audio or audio_sample:
                if audio_sample:
                    item = get_sample(audio_sample, "audio")
                    selected.append(item)
                    signal = await run_in_threadpool(sample_audio, item)
                else:
                    signal = await run_in_threadpool(
                        decode_audio,
                        await save_upload(audio, temp, "audio"),
                        max_seconds=60,
                        sample_rate_target=32000,
                    )
                evidence.append(await run_in_threadpool(models.analyze_audio, signal, 32000, use_pretrained_global=use_pretrained_global))
            if image or image_sample:
                if image_sample:
                    item = get_sample(image_sample, "image")
                    selected.append(item)
                    image_path = sample_path(item)
                else:
                    image_path = await save_upload(image, temp, "image")
                picture = await run_in_threadpool(open_image, image_path)
                picture.thumbnail((1600, 1600))
                evidence.append(await run_in_threadpool(models.analyze_image, picture, use_pretrained_global=use_pretrained_global))
        if len(selected) == 1 and len(evidence) == 1:
            item = selected[0]
            if latitude is None and longitude is None:
                latitude, longitude = item.latitude, item.longitude
            timestamp = timestamp or item.timestamp
        prediction, review = investigate(
            evidence, latitude, longitude, timestamp, models=models, weather=weather,
        )
        if signal is not None:
            start = review["sensors"][0]["inspect_window"]["start"]
            visualization = await run_in_threadpool(preview_signal, signal, start)
        if sensitivity:
            from .sensitivity import add_sensitivity

            await run_in_threadpool(add_sensitivity, review, evidence, models, signal, picture)
        if use_adaption:
            prediction = await run_in_threadpool(adaption_explain, prediction)
        if len(selected) > 1:
            caveat = "The selected reference samples form a simulated combined observation."
            prediction.explanation += " " + caveat
            review["limitations"].append(caveat)
        return {
            "prediction": prediction.model_dump(),
            "investigation": review,
            "visualization": visualization,
            "samples": [item.model_dump(exclude={"path"}) for item in selected],
            "simulated_pair": len(selected) > 1,
            "audio_limit_seconds": 60,
        }
    except HTTPException:
        raise
    except (OSError, ValueError, RuntimeError) as exc:
        raise HTTPException(
            422,
            f"Unable to process observation ({type(exc).__name__}). Check the file format and model setup.",
        ) from exc


@app.post("/api/analyze/multi")
async def analyze_multi(
    audios: Annotated[list[UploadFile], File(default_factory=list)],
    images: Annotated[list[UploadFile], File(default_factory=list)],
    latitude: Annotated[float | None, Form()] = None,
    longitude: Annotated[float | None, Form()] = None,
    timestamp: Annotated[str | None, Form()] = None,
    context_weather: Annotated[str | None, Form()] = None,
    use_pretrained_global: Annotated[bool, Form()] = True,
    use_adaption: Annotated[bool, Form()] = True,
):
    file_count = len(audios) + len(images)
    if not file_count:
        raise HTTPException(400, "Choose at least one audio recording or image")
    if file_count > MAX_MULTI_FILES:
        raise HTTPException(400, f"Combine up to {MAX_MULTI_FILES} files per observation")
    if latitude is not None and not -90 <= latitude <= 90:
        raise HTTPException(422, "Invalid latitude")
    if longitude is not None and not -180 <= longitude <= 180:
        raise HTTPException(422, "Invalid longitude")

    uploads: dict[Modality, list[UploadFile]] = {"audio": audios, "image": images}
    pooled: list[ModalityEvidence] = []
    per_file: list[FileEvidence] = []
    within_conflicts: dict[Modality, bool] = {}
    pooling_notes: dict[Modality, str] = {}
    audio_preview: tuple[ModalityEvidence, np.ndarray] | None = None
    weather = _parse_context_weather(context_weather)
    try:
        models = await run_in_threadpool(get_models)
        with TemporaryDirectory(prefix="canopy-encounter-") as tmp:
            temp = Path(tmp)
            for modality, files in uploads.items():
                if not files:
                    continue
                labeled_items = []
                for index, file in enumerate(files):
                    path = await save_upload(file, temp, f"{modality}-{index}")
                    if modality == "audio":
                        signal = await run_in_threadpool(
                            decode_audio, path, max_seconds=60, sample_rate_target=32000,
                            local_only=True,
                        )
                        item = await run_in_threadpool(
                            models.analyze_audio, signal, 32000,
                            use_pretrained_global=use_pretrained_global,
                        )
                        if audio_preview is None or (
                            item.classification != "noise"
                            and (audio_preview[0].classification == "noise"
                                 or item.quality > audio_preview[0].quality)
                        ):
                            audio_preview = (item, signal)
                    else:
                        picture = await run_in_threadpool(open_image, path)
                        picture.thumbnail((1600, 1600))
                        item = await run_in_threadpool(
                            models.analyze_image, picture, use_pretrained_global=use_pretrained_global,
                        )
                    path.unlink()
                    labeled_items.append((file.filename or path.name, item))
                evidence, weights, conflict, note = pool_modality_evidence(modality, labeled_items)
                pooled.append(evidence)
                within_conflicts[modality] = conflict
                pooling_notes[modality] = note or f"Pooled species scores from {counted(len(files), 'uploaded file')}."
                per_file.extend(
                    file_breakdown(filename, item, weights[index])
                    for index, (filename, item) in enumerate(labeled_items)
                )

        prediction, review = await run_in_threadpool(
            investigate, pooled, latitude, longitude, timestamp, models=models, weather=weather,
        )
        # The single/paired fusion gate can favor a strong image over weaker audio.
        # In an encounter, disjoint credible known evidence still needs review.
        cross_conflict = prediction.conflict or known_species_conflict(pooled)
        summary = build_multi_summary(
            per_file, within_conflicts, cross_conflict,
            sum(item["excluded_as_noise"] for item in per_file),
        )
        if summary["agreement_status"] == "conflict":
            prediction.classification = "ambiguous"
            prediction.conflict = True
            prediction.confidence_cap = 0.45
            prediction.confidence = min(prediction.confidence, prediction.confidence_cap)
            prediction.explanation = summary["agreement_note"]
            review["reason"] = summary["agreement_note"]
            review["next_check"] = "Review the files individually and verify they came from the same encounter."
            terms = review["priority_terms"]
            terms["conflict"] = 0.12
            prediction.investigation_priority = min(1.0, sum(terms.values()))
            for replay in review["single_sensor_replays"]:
                replay["decision_changed"] = replay["classification"] != prediction.classification
        for sensor in review["sensors"]:
            sensor["decision_evidence"] = pooling_notes[sensor["modality"]]
            sensor["calibration"] = None

        visualization = None
        if audio_preview is not None:
            audio_item, representative = audio_preview
            window = sensor_report(audio_item, None).get("inspect_window")
            start = window["start"] if window else 0
            visualization = await run_in_threadpool(preview_signal, representative, start)
        if use_adaption:
            prediction = await run_in_threadpool(adaption_explain, prediction)
            if prediction.conflict and review["reason"] not in prediction.explanation:
                prediction.explanation += " " + review["reason"]
        caveat = (
            f"Pooled from {counted(len(images), 'image')} and {counted(len(audios), 'audio clip')} into a "
            "multi-evidence summary; verify individual files for consistency."
        )
        prediction.explanation += " " + caveat
        review["limitations"].append(caveat)
        return {
            "prediction": prediction.model_dump(),
            "investigation": review,
            "visualization": visualization,
            "samples": [],
            "simulated_pair": False,
            "audio_limit_seconds": 60,
            "multi_evidence": summary,
        }
    except HTTPException:
        raise
    except (OSError, ValueError, RuntimeError) as exc:
        raise HTTPException(
            422,
            f"Unable to process observation ({type(exc).__name__}). Check the file format and model setup.",
        ) from exc
