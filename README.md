# Face-Access Guard

Sistema de control de acceso basado en reconocimiento facial en tiempo real. Detecta si las personas frente a una o varias cámaras están autorizadas y, ante un intruso confirmado, guarda evidencia local y envía una alerta por Telegram junto con su registro en el panel web.

## Características

- **Pipeline de IA en dos etapas**: `MTCNN` (detección y alineación facial a `160×160`) + `InceptionResnetV1` preentrenado en `VGGFace2` (embeddings normalizados de 512 dimensiones).
- **Reconocimiento métrico**: comparación por distancia L2 contra matrices multipose `(N, 512)` por usuario, sin necesidad de reentrenar la red al añadir o eliminar perfiles.
- **Anti-spam de alertas**: máquina de estados `IntruderEpisode` con *debounce*, periodo de gracia y *cooldown* por cámara.
- **Alertas asíncronas**: evidencia JPG con identificador UUID y envío por Telegram en hilo `daemon` sin bloquear el video.
- **Multi-cámara y Panel Web**: servidor FastAPI con autenticación PBKDF2-SHA256, roles (`admin`, `operator`, `viewer`), streaming MJPEG, actualización automática de eventos, enrolamiento web y configuración en caliente.
- **Evaluación cuantitativa**: script `evaluate.py` para medir Accuracy, Precision, Recall, F1, FAR, FRR y latencia de inferencia.
- **Docker**: despliegue listo con `docker compose up -d --build`.

## Arquitectura

```
Cámara(s) (camera.py)
   │
   ▼
WebCameraWorker / CLI monitor (web_worker.py / main.py)
   │
   ├──► FacePipeline (face_pipeline.py): MTCNN ──► InceptionResnetV1 (512-dim)
   │                                                      │
   │                                                      ▼
   │                                            recognition.match() ◄── database/embeddings.npz
   │                                                      │
   ├──► IntruderEpisode (debounce + gracia + cooldown) ◄──┘
   │          │
   │          ▼
   │    AlertManager (alerts.py) ──► JPG local (alerts/) + Telegram Bot API
   │
   └──► WebStore (web_store.py / SQLite) ◄──► FastAPI (web_app.py) ◄──► Panel Web (web/)
```

## Requisitos e instalación

- Python 3.12+
- OpenCV y PyTorch (CPU o CUDA)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Configuración

Copia la plantilla [`.env.example`](.env.example) a `.env` y define al menos `WEB_ADMIN_PASSWORD`:

```bash
cp .env.example .env
```

Variables principales:

```ini
CAMERA_INDEX=0
CAMERA_INDEXES=0
THRESHOLD_L2=0.75
DEBOUNCE_SECONDS=3.0
INTRUDER_CLEAR_SECONDS=2.0
COOLDOWN_SECONDS=60.0
PROCESS_EVERY_N_FRAMES=3
TELEGRAM_TOKEN=tu_token
TELEGRAM_CHAT_ID=tu_chat_id

# Panel web
WEB_ADMIN_USER=admin
WEB_ADMIN_PASSWORD=contraseña_segura   # Obligatorio definir antes de iniciar
WEB_CAMERA_ENABLED=false
TIMEZONE=America/Guatemala
```

> **Importante:** `WEB_ADMIN_PASSWORD` debe definirse explícitamente; [web_app.py](web_app.py) detiene el arranque si está vacía.

## Uso (CLI)

```bash
# Enrolar una persona (24 muestras multipose por defecto)
.venv/bin/python main.py enroll --employee NombrePersona --samples 24

# Monitor en una cámara
.venv/bin/python main.py monitor --camera 0

# Monitor multi-cámara
.venv/bin/python main.py monitor --cameras 0,2
```

## Uso (Panel Web)

```bash
# Desarrollo local
.venv/bin/uvicorn web_app:app --host 0.0.0.0 --port 8000

# Producción con Docker
docker compose up -d --build
```

Abre `http://localhost:8000/login` e inicia sesión con las credenciales configuradas en `.env`. Consulta más detalles de endpoints en [README_WEB.md](README_WEB.md).

## Evaluación de métricas de IA

```bash
# Evaluar sobre un directorio con subcarpetas por persona (y opcionalmente 'unknown/')
.venv/bin/python evaluate.py --dataset ruta/al/dataset --thresholds 0.55 0.65 0.75 0.85 0.95

# Evaluar embeddings guardados + imágenes de impostores
.venv/bin/python evaluate.py --from-database database/embeddings.npz --impostor-dir alerts

# Prueba rápida sin dataset externo (embeddings sintéticos)
.venv/bin/python evaluate.py --synthetic
```

## Pruebas automatizadas

```bash
.venv/bin/python -m unittest discover -s tests -v
```

## Estructura del proyecto

```text
face_access_guard/
├── main.py             # CLI: enroll, monitor e IntruderEpisode
├── recognition.py      # Función match() compartida por distancia L2
├── face_pipeline.py    # MTCNN + InceptionResnetV1 (VGGFace2)
├── camera.py           # Apertura y lectura de cámaras OpenCV
├── database.py         # Carga, normalización y guardado atómico (.npz)
├── alerts.py           # Evidencia JPG local y envío asíncrono a Telegram
├── config.py           # Settings inmutables cargados desde .env
├── evaluate.py         # Script de experimentación (FAR, FRR, F1, latencia)
├── web_app.py          # API FastAPI y endpoints MJPEG/auth/admin
├── web_worker.py       # Hilo de captura y reconocimiento para la web
├── web_store.py        # Persistencia SQLite (eventos, usuarios, sesiones, logs)
├── web/                # Frontend HTML/CSS/JS
├── tests/              # Suite unittest
├── .env.example        # Plantilla de variables de entorno
├── .github/workflows/  # CI con GitHub Actions
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

## Respaldo recomendado

```bash
tar -czf respaldo-$(date +%Y%m%d).tar.gz .env database alerts
```

## Seguridad operativa

- Definir una contraseña robusta en `WEB_ADMIN_PASSWORD` antes del primer arranque.
- Crear usuarios con el rol mínimo necesario (`operator`, `viewer`).
- Mantener el servicio detrás de firewall o VPN y configurar `WEB_API_KEY` si aplica.
- Revocar y regenerar el token de Telegram si fue expuesto.
- No publicar `.env`, bases de datos ni imágenes de evidencias.
