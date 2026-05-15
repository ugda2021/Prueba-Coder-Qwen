# Image Upscaling Service

Servicio RESTful de upscaling de imágenes con control preciso de dimensiones y peso final, utilizando AI (Real-ESRGAN) y compresión adaptativa.

## 📁 Estructura del Proyecto

```
/workspace
├── app/
│   ├── __init__.py          # Package marker
│   ├── config.py            # Configuración y variables de entorno
│   ├── main.py              # FastAPI application y endpoints
│   ├── pipeline.py          # Funciones de procesamiento (validate, upscale, compress)
│   ├── storage.py           # Módulo opcional para Alibaba Cloud OSS
│   └── worker.py            # Celery tasks para procesamiento asíncrono
├── Dockerfile               # Multi-stage build para API y Worker
├── docker-compose.yml       # Orquestación de servicios (API, Worker, Redis, Beat)
├── requirements.txt         # Dependencias Python
├── DEPLOYMENT.md            # Guía completa de despliegue en Alibaba Cloud
├── OPTIMIZATION.md          # Notas de optimización y troubleshooting
└── README.md                # Este archivo
```

## 🚀 Inicio Rápido

### Con Docker Compose (Recomendado)

```bash
# Construir y ejecutar todos los servicios
docker-compose up --build

# El servicio estará disponible en http://localhost:8000
# Swagger UI: http://localhost:8000/docs
```

### Servicios Incluidos

| Servicio | Puerto | Descripción |
|----------|--------|-------------|
| api | 8000 | FastAPI server |
| worker | - | Celery worker para procesamiento |
| beat | - | Scheduler para tareas periódicas |
| redis | 6379 | Message broker y backend |

## 📡 Endpoints API

### POST /upload
Subir imagen para procesamiento.

```bash
curl -X POST "http://localhost:8000/upload" \
  -F "file=@input.jpg" \
  -F "target_width=1920" \
  -F "target_height=1080" \
  -F "target_size_kb=500"
```

Response:
```json
{
  "success": true,
  "job_id": "abc123...",
  "status": "queued",
  "message": "Image queued for processing"
}
```

### GET /status/{job_id}
Verificar estado del procesamiento.

```bash
curl "http://localhost:8000/status/abc123..."
```

### GET /download/{job_id}/{filename}
Descargar imagen procesada.

```bash
curl -O "http://localhost:8000/download/abc123.../upscaled_image.jpg"
```

### GET /health
Health check del servicio.

```bash
curl "http://localhost:8000/health"
```

## ⚙️ Configuración

Crear archivo `.env` para personalizar:

```bash
# GPU Settings
FORCE_CPU=false          # Set to true if no GPU available

# OSS Settings (Optional)
OSS_ENABLED=false
OSS_ENDPOINT=oss-cn-hangzhou.aliyuncs.com
OSS_ACCESS_KEY_ID=your-key-id
OSS_ACCESS_KEY_SECRET=your-key-secret
OSS_BUCKET_NAME=your-bucket

# Limits
MAX_UPLOAD_SIZE_MB=50
MAX_DIMENSION=4096
COMPRESSION_MAX_ITERATIONS=15
```

## 🔧 Características Técnicas

### Modelo AI: Real-ESRGAN
- **Licencia**: MIT (open-source, permisiva)
- **Arquitectura**: RRDBNet con 6 bloques
- **Ventajas sobre SwinIR**:
  - Mejor manejo de artefactos del mundo real
  - Más robusto para fotos generales
  - Inferencia más rápida en hardware común

### Compresión Adaptativa
- Algoritmo de búsqueda binaria sobre parámetro `quality`
- Tolerancia: ±5% del tamaño objetivo
- Máximo 15 iteraciones
- Fallback automático JPEG si PNG excede límite

### Concurrencia
- Celery + Redis para cola de tareas
- Workers escalables horizontalmente
- Progress tracking en tiempo real

## 📊 Métricas y Monitoreo

```bash
# Ver métricas del servicio
curl "http://localhost:8000/metrics"

# Logs en tiempo real
docker-compose logs -f worker
docker-compose logs -f api
```

## 🛠️ Troubleshooting

### Error: GPU no detectada
```bash
# Verificar drivers NVIDIA
nvidia-smi

# Forzar modo CPU
export FORCE_CPU=true
docker-compose up -d
```

### Error: Memoria insuficiente
```bash
# Reducir tile size en app/pipeline.py (línea ~156)
tile=128  # En lugar de 256

# O reducir concurrent workers
docker-compose up -d --scale worker=1
```

## 📝 Licencia

MIT License - Todos los componentes son open-source.

## 👥 Autores

Diseñado e implementado siguiendo mejores prácticas de:
- Machine Learning Engineering (DeepMind)
- Cloud Architecture (Alibaba Cloud)
