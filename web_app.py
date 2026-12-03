"""Aplicación web FastAPI para monitoreo, enrolamiento, eventos, usuarios y configuración."""
from __future__ import annotations

import os
import cv2
import numpy as np
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from dataclasses import replace

from fastapi import FastAPI, HTTPException, Request, UploadFile, File
from fastapi.responses import HTMLResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from slowapi import Limiter
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded
from slowapi.middleware import SlowAPIMiddleware

from config import Settings
from database import delete_profile, load_database, save_database
from web_store import WebStore
from web_worker import WebCameraWorker

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "web"
settings = Settings()
store = WebStore(settings.base_dir / "database" / "web.sqlite3")
worker = WebCameraWorker(settings, store)
enrollment_sessions: dict[str, dict] = {}
enrollment_lock = threading.Lock()

_admin_user = os.getenv("WEB_ADMIN_USER", "admin")
_admin_pass = os.getenv("WEB_ADMIN_PASSWORD", "")
if not _admin_pass:
    raise RuntimeError(
        "WEB_ADMIN_PASSWORD no está configurada. "
        "Define la variable en .env antes de iniciar el servidor."
    )
store.ensure_admin(_admin_user, _admin_pass)

limiter = Limiter(key_func=get_remote_address)


def require_api_key(request: Request) -> None:
    api_key = os.getenv("WEB_API_KEY")
    if not api_key:
        return
    if request.headers.get("X-API-Key") != api_key:
        raise HTTPException(status_code=401, detail="API key inválida")


def require_session(request: Request) -> dict:
    token = request.cookies.get("session")
    user = store.get_session(token)
    if user is None:
        raise HTTPException(status_code=401, detail="Inicie sesión")
    return user


@asynccontextmanager
async def lifespan(app: FastAPI):
    store.save_cameras(settings.camera_indexes)
    if os.getenv("WEB_CAMERA_ENABLED", "false").lower() == "true":
        worker.start()
    yield
    worker.stop()


app = FastAPI(
    title="Face-Access Guard",
    version="1.0.0",
    lifespan=lifespan,
)
app.state.limiter = limiter
app.add_middleware(SlowAPIMiddleware)

app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/", response_class=HTMLResponse)
async def dashboard() -> HTMLResponse:
    return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/dashboard", response_class=HTMLResponse)
async def dashboard_alias(request: Request) -> HTMLResponse:
    require_session(request)
    return HTMLResponse((STATIC_DIR / "index.html").read_text(encoding="utf-8"))


@app.get("/login", response_class=HTMLResponse)
async def login_page() -> HTMLResponse:
    path = STATIC_DIR / "login.html"
    return HTMLResponse(path.read_text(encoding="utf-8"))


@app.post("/api/auth/login")
@limiter.limit("10/minute")
async def login(request: Request) -> dict:
    payload = await request.json()
    user = store.authenticate(payload.get("username", ""), payload.get("password", ""))
    if user is None:
        store.add_log("warning", "auth", "Intento de inicio de sesión fallido",
                      payload.get("username"))
        raise HTTPException(status_code=401, detail="Credenciales inválidas")
    token = store.create_session(user["id"])
    store.add_log("info", "auth", "Inicio de sesión", user["username"])
    response = Response(content='{"status":"ok"}', media_type="application/json")
    response.set_cookie(
        "session",
        token,
        httponly=True,
        samesite="lax",
        max_age=43200,
    )
    return response


@app.post("/api/auth/logout")
async def logout(request: Request) -> dict:
    token = request.cookies.get("session")
    user = store.get_session(token)
    store.delete_session(token)
    if user:
        store.add_log("info", "auth", "Cierre de sesión", user["username"])
    response = Response(content='{"status":"ok"}', media_type="application/json")
    response.delete_cookie("session")
    return response


@app.get("/api/auth/me")
async def auth_me(request: Request) -> dict:
    return require_session(request)


@app.post("/api/auth/change-password")
async def change_password(request: Request) -> dict:
    user = require_session(request)
    payload = await request.json()
    current_password = str(payload.get("current_password", ""))
    new_password = str(payload.get("new_password", ""))
    if len(new_password) < 8:
        raise HTTPException(status_code=400, detail="La nueva contraseña debe tener al menos 8 caracteres")
    if not store.change_password(user["id"], current_password, new_password):
        raise HTTPException(status_code=400, detail="La contraseña actual es incorrecta")
    token = request.cookies.get("session")
    store.delete_session(token)
    store.add_log("warning", "auth", "Contraseña cambiada", user["username"])
    response = Response(content='{"status":"ok","logout":true}', media_type="application/json")
    response.delete_cookie("session")
    return response


@app.get("/health")
@app.get("/api/health")
async def health(request: Request) -> dict:
    user_agent = request.headers.get("user-agent", "Desconocido")
    if request.url.path == "/health":
        print(f"[HEALTH-PROBE] Petición a /health desde {request.client.host}:{request.client.port} | User-Agent: {user_agent}")
    running = worker.is_running()
    recognition_statuses = sorted({
        state.recognition_status
        for state in worker.states.values()
    })
    return {
        "status": "ok",
        "camera_worker_enabled": running,
        "service_status": "running" if running else "stopped",
        "recognition_statuses": recognition_statuses,
    }


@app.post("/api/service/stop")
async def stop_service(request: Request) -> dict:
    user = require_session(request)
    if user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Se requiere rol administrador")
    worker.stop()
    store.add_log("warning", "service", "Servicio de monitoreo detenido", user["username"])
    return {"status": "ok", "service_status": "stopped"}


@app.post("/api/service/start")
async def start_service(request: Request) -> dict:
    user = require_session(request)
    if user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Se requiere rol administrador")
    worker.start()
    store.add_log("info", "service", "Servicio de monitoreo iniciado", user["username"])
    return {"status": "ok", "service_status": "running"}


@app.get("/api/cameras")
async def cameras(request: Request) -> dict:
    require_session(request)
    return {
        "configured": list(settings.camera_indexes),
        "cameras": worker.get_status(),
    }


@app.post("/api/cameras/{camera_index}/enable")
async def enable_camera(camera_index: int, request: Request) -> dict:
    user = require_session(request)
    if not worker.is_running():
        raise HTTPException(
            status_code=409,
            detail="Inicie el servicio antes de activar una cámara",
        )
    store.set_camera_enabled(camera_index, True)
    if not worker.set_camera_enabled(camera_index, True):
        store.set_camera_enabled(camera_index, False)
        store.add_log("error", "camera", f"No se pudo activar la cámara: {camera_index}", user["username"])
        raise HTTPException(
            status_code=503,
            detail=f"No se pudo acceder a la cámara {camera_index}. Verifica que esté conectada y disponible.",
        )
    store.add_log("info", "camera", f"Cámara habilitada: {camera_index}", user["username"])
    return {"camera_index": camera_index, "enabled": True}


@app.post("/api/cameras/{camera_index}/disable")
async def disable_camera(camera_index: int, request: Request) -> dict:
    user = require_session(request)
    store.set_camera_enabled(camera_index, False)
    worker.set_camera_enabled(camera_index, False)
    store.add_log("info", "camera", f"Cámara deshabilitada: {camera_index}", user["username"])
    return {"camera_index": camera_index, "enabled": False}


@app.get("/api/profiles")
async def profiles(request: Request) -> dict:
    require_session(request)
    if not settings.database_path.exists():
        return {"profiles": []}
    database = load_database(settings.database_path)
    return {
        "profiles": [
            {
                "name": name,
                "embeddings": len(matrix),
                "embedding_size": int(matrix.shape[1]),
                "configuration": (
                    store.get_profile_meta(name)
                    or {
                        "enrollment_method": "Legacy",
                        "camera_index": None,
                        "threshold_l2": settings.threshold_l2,
                        "min_samples": settings.min_enrollment_samples,
                        "blur_threshold": settings.blur_threshold,
                        "created_at": None,
                    }
                ),
            }
            for name, matrix in database.items()
        ]
    }


@app.delete("/api/profiles/{name}")
async def remove_profile(name: str, request: Request) -> dict:
    user = require_session(request)
    if user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Se requiere rol administrador")
    if not settings.database_path.exists():
        raise HTTPException(status_code=404, detail="Perfil no encontrado")
    removed = delete_profile(settings.database_path, name)
    if not removed:
        raise HTTPException(status_code=404, detail="Perfil no encontrado")
    store.delete_profile_meta(name)
    worker.invalidate_database()
    store.add_log(
        "warning",
        "enrollment",
        f"Perfil eliminado: {name}",
        user["username"],
    )
    return {"status": "ok", "name": name}


@app.get("/api/events")
async def events(request: Request, limit: int = 100) -> dict:
    require_session(request)
    return {"events": store.list_events(limit)}


@app.get("/api/events/{event_id}")
async def event_detail(event_id: int, request: Request) -> dict:
    require_session(request)
    event = store.get_event(event_id)
    if event is None:
        raise HTTPException(status_code=404, detail="Evento no encontrado")
    return event


@app.get("/api/users")
async def users(request: Request) -> dict:
    user = require_session(request)
    if user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Se requiere rol administrador")
    return {"users": store.list_users()}


@app.post("/api/users")
async def create_web_user(request: Request) -> dict:
    user = require_session(request)
    if user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Se requiere rol administrador")
    payload = await request.json()
    username = str(payload.get("username", "")).strip()
    password = str(payload.get("password", ""))
    role = str(payload.get("role", "operator"))
    if len(username) < 3 or len(password) < 8:
        raise HTTPException(status_code=400, detail="Usuario o contraseña inválidos")
    if role not in ("admin", "operator", "viewer"):
        raise HTTPException(status_code=400, detail="Rol inválido")
    try:
        created = store.create_user(username, password, role)
    except ValueError as error:
        detail = str(error)
        status = 409 if detail == "El usuario ya existe" else 400
        raise HTTPException(status_code=status, detail=detail) from error
    store.add_log("info", "auth", f"Usuario creado por {user['username']}: {username}",
                  user["username"])
    return created


@app.get("/api/logs")
async def logs(request: Request, limit: int = 300) -> dict:
    user = require_session(request)
    if user["role"] not in ("admin", "operator"):
        raise HTTPException(status_code=403, detail="Sin permiso")
    return {"logs": store.list_logs(limit)}


@app.get("/api/config")
async def get_config(request: Request) -> dict:
    require_session(request)
    persisted = store.get_settings()
    values = {
        "threshold_l2": persisted.get("THRESHOLD_L2", str(settings.threshold_l2)),
        "debounce_seconds": persisted.get("DEBOUNCE_SECONDS", str(settings.debounce_seconds)),
        "intruder_clear_seconds": persisted.get(
            "INTRUDER_CLEAR_SECONDS", str(settings.intruder_clear_seconds)
        ),
        "cooldown_seconds": persisted.get("COOLDOWN_SECONDS", str(settings.cooldown_seconds)),
        "process_every_n_frames": persisted.get(
            "PROCESS_EVERY_N_FRAMES", str(settings.process_every_n_frames)
        ),
        "min_enrollment_samples": persisted.get(
            "MIN_ENROLLMENT_SAMPLES", str(settings.min_enrollment_samples)
        ),
        "blur_threshold": persisted.get("BLUR_THRESHOLD", str(settings.blur_threshold)),
        "camera_indexes": persisted.get("CAMERA_INDEXES", ",".join(map(str, settings.camera_indexes))),
    }
    return values


@app.put("/api/config")
async def update_config(request: Request) -> dict:
    global settings
    user = require_session(request)
    if user["role"] != "admin":
        raise HTTPException(status_code=403, detail="Se requiere rol administrador")
    payload = await request.json()
    whitelist = {
        "threshold_l2": "THRESHOLD_L2",
        "debounce_seconds": "DEBOUNCE_SECONDS",
        "intruder_clear_seconds": "INTRUDER_CLEAR_SECONDS",
        "cooldown_seconds": "COOLDOWN_SECONDS",
        "process_every_n_frames": "PROCESS_EVERY_N_FRAMES",
        "min_enrollment_samples": "MIN_ENROLLMENT_SAMPLES",
        "blur_threshold": "BLUR_THRESHOLD",
        "camera_indexes": "CAMERA_INDEXES",
    }
    values: dict[str, str] = {}
    for field, env_name in whitelist.items():
        if field in payload:
            values[env_name] = str(payload[field]).strip()

    numeric_fields = set(whitelist.values()) - {"CAMERA_INDEXES"}
    for env_name in numeric_fields:
        value = values.get(env_name)
        if value is not None:
            try:
                if float(value) < 0:
                    raise ValueError
            except ValueError as error:
                raise HTTPException(status_code=400, detail=f"Valor inválido: {env_name}") from error

    store.set_settings(values)
    env_path = settings.base_dir / ".env"
    env_lines = env_path.read_text(encoding="utf-8").splitlines() if env_path.exists() else []
    env_keys = set(values)
    updated = []
    seen = set()
    for line in env_lines:
        if "=" in line:
            key = line.split("=", 1)[0].strip()
            if key in env_keys:
                updated.append(f"{key}={values[key]}")
                seen.add(key)
                continue
        updated.append(line)
    for key in sorted(env_keys - seen):
        updated.append(f"{key}={values[key]}")
    env_path.write_text("\n".join(updated).rstrip() + "\n", encoding="utf-8")

    for key, value in values.items():
        os.environ[key] = value
    settings = replace(
        settings,
        threshold_l2=float(values.get("THRESHOLD_L2", settings.threshold_l2)),
        debounce_seconds=float(values.get("DEBOUNCE_SECONDS", settings.debounce_seconds)),
        intruder_clear_seconds=float(
            values.get("INTRUDER_CLEAR_SECONDS", settings.intruder_clear_seconds)
        ),
        cooldown_seconds=float(values.get("COOLDOWN_SECONDS", settings.cooldown_seconds)),
        process_every_n_frames=int(
            values.get("PROCESS_EVERY_N_FRAMES", settings.process_every_n_frames)
        ),
        min_enrollment_samples=int(
            values.get("MIN_ENROLLMENT_SAMPLES", settings.min_enrollment_samples)
        ),
        blur_threshold=float(values.get("BLUR_THRESHOLD", settings.blur_threshold)),
        camera_indexes=tuple(
            int(index)
            for index in values.get("CAMERA_INDEXES", ",".join(map(str, settings.camera_indexes))).split(",")
            if index.strip()
        ),
    )
    worker.update_settings(settings)
    store.add_log("warning", "config", "Configuración actualizada", user["username"])
    return {"status": "ok", "updated": values}


@app.post("/api/events")
async def create_event(request: Request) -> dict:
    user = require_session(request)
    payload = await request.json()
    event = store.add_event(
        camera_index=payload.get("camera_index"),
        event_type=payload.get("event_type", "manual"),
        status=payload.get("status", "recorded"),
        distance=payload.get("distance"),
        evidence_path=payload.get("evidence_path"),
    )
    return event


@app.post("/api/enroll/images")
async def enroll_images(
    request: Request,
    name: str,
    files: list[UploadFile] = File(...),
) -> dict:
    user = require_session(request)
    if not name.strip():
        raise HTTPException(status_code=400, detail="Nombre requerido")
    from face_pipeline import FacePipeline

    pipeline = FacePipeline(settings)
    embeddings: list[np.ndarray] = []
    rejected = 0
    for upload in files:
        content = await upload.read()
        image = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            rejected += 1
            continue
        detections = pipeline.detect(image)
        if len(detections) != 1:
            rejected += 1
            continue
        if pipeline.quality_score(image) < settings.blur_threshold:
            rejected += 1
            continue
        embedding = detections[0].embedding
        if embeddings:
            distance = min(
                float(np.linalg.norm(embedding - previous))
                for previous in embeddings
            )
            if distance < settings.enrollment_min_distance:
                rejected += 1
                continue
        embeddings.append(embedding)

    target = max(settings.min_enrollment_samples, 1)
    if len(embeddings) < target:
        raise HTTPException(
            status_code=400,
            detail=f"Se aceptaron {len(embeddings)} muestras; se requieren {target}",
        )

    database = load_database(settings.database_path) if settings.database_path.exists() else {}
    database[name.strip()] = np.asarray(embeddings, dtype=np.float32)
    save_database(settings.database_path, database)
    store.save_profile_meta(
        name.strip(),
        enrollment_method="imagenes",
        camera_index=None,
        threshold_l2=settings.threshold_l2,
        min_samples=len(embeddings),
        blur_threshold=settings.blur_threshold,
    )
    worker.invalidate_database()
    store.add_log("info", "enrollment",
                  f"Perfil creado: {name.strip()} ({len(embeddings)} muestras)",
                  user["username"])
    return {
        "name": name.strip(),
        "accepted": len(embeddings),
        "rejected": rejected,
    }


@app.post("/api/enroll/manual/start")
async def manual_enroll_start(request: Request) -> dict:
    user = require_session(request)
    payload = await request.json()
    name = str(payload.get("name", "")).strip()
    camera_index = int(payload.get("camera_index", settings.camera_index))
    if not name:
        raise HTTPException(status_code=400, detail="Nombre requerido")
    session_id = uuid.uuid4().hex
    with enrollment_lock:
        enrollment_sessions[session_id] = {
            "name": name,
            "camera_index": camera_index,
            "embeddings": [],
        }
    store.add_log("info", "enrollment", f"Inició enrolamiento manual: {name}",
                  user["username"])
    return {
        "session_id": session_id,
        "camera_index": camera_index,
        "target": settings.min_enrollment_samples,
    }


@app.post("/api/enroll/manual/{session_id}/capture")
async def manual_enroll_capture(session_id: str, request: Request) -> dict:
    user = require_session(request)
    with enrollment_lock:
        session = enrollment_sessions.get(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Sesión de enrolamiento no encontrada")
    jpeg = worker.get_jpeg(session["camera_index"])
    if jpeg is None:
        raise HTTPException(status_code=409, detail="La cámara no tiene frame disponible")
    frame = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=422, detail="No se pudo decodificar el frame")
    from face_pipeline import FacePipeline
    pipeline = FacePipeline(settings)
    detections = pipeline.detect(frame)
    if len(detections) != 1:
        return {"accepted": False, "reason": "Debe haber exactamente un rostro"}
    if pipeline.quality_score(frame) < settings.blur_threshold:
        return {"accepted": False, "reason": "Imagen borrosa"}
    embedding = detections[0].embedding
    with enrollment_lock:
        embeddings = session["embeddings"]
        if embeddings:
            distance = min(
                float(np.linalg.norm(embedding - previous))
                for previous in embeddings
            )
            if distance < settings.enrollment_min_distance:
                return {"accepted": False, "reason": "Captura demasiado similar"}
        embeddings.append(embedding)
        count = len(embeddings)
    return {
        "accepted": True,
        "count": count,
        "target": settings.min_enrollment_samples,
        "complete": count >= settings.min_enrollment_samples,
    }


@app.post("/api/enroll/manual/{session_id}/finish")
async def manual_enroll_finish(session_id: str, request: Request) -> dict:
    user = require_session(request)
    with enrollment_lock:
        session = enrollment_sessions.get(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Sesión de enrolamiento no encontrada")
        embeddings = list(session["embeddings"])
    if len(embeddings) < settings.min_enrollment_samples:
        raise HTTPException(
            status_code=400,
            detail=f"Se requieren {settings.min_enrollment_samples} muestras",
        )
    database = load_database(settings.database_path) if settings.database_path.exists() else {}
    name = session["name"]
    database[name] = np.asarray(embeddings, dtype=np.float32)
    save_database(settings.database_path, database)
    store.save_profile_meta(
        name,
        enrollment_method="camara",
        camera_index=session["camera_index"],
        threshold_l2=settings.threshold_l2,
        min_samples=len(embeddings),
        blur_threshold=settings.blur_threshold,
    )
    worker.invalidate_database()
    with enrollment_lock:
        enrollment_sessions.pop(session_id, None)
    store.add_log("info", "enrollment",
                  f"Perfil creado por cámara: {name} ({len(embeddings)} muestras)",
                  user["username"])
    return {"name": name, "accepted": len(embeddings)}


@app.get("/api/evidence")
async def evidence(request: Request) -> dict:
    require_session(request)
    paths = sorted(
        settings.alerts_dir.glob("intruder_*.jpg"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    return {
        "files": [
            {"name": path.name, "url": f"/api/evidence/{path.name}"}
            for path in paths[:100]
        ]
    }


@app.get("/api/evidence/{filename}")
async def evidence_file(filename: str, request: Request) -> Response:
    require_session(request)
    path = settings.alerts_dir / filename
    if path.parent != settings.alerts_dir or not path.is_file():
        raise HTTPException(status_code=404, detail="Evidencia no encontrada")
    return Response(
        content=path.read_bytes(),
        media_type="image/jpeg",
        headers={"Cache-Control": "private, max-age=300"},
    )


def mjpeg_generator(camera_index: int):
    import time
    while True:
        jpeg = worker.get_jpeg(camera_index)
        if jpeg:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
            )
        time.sleep(0.05)


@app.get("/api/stream/{camera_index}")
async def stream(camera_index: int, request: Request) -> StreamingResponse:
    require_session(request)
    return StreamingResponse(
        mjpeg_generator(camera_index),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )
