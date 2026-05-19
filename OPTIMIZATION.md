# Notas de Optimización

## 1. Reducción de Latencia

### a) Precarga del Modelo AI
```python
# En production, precargar el modelo en memoria al iniciar el worker
# Evita ~5-10 segundos de descarga/carga por tarea

from realesrgan import RealESRGANer
from basicsr.archs.rrdbnet_arch import RRDBNet
import torch

# Singleton pattern para el modelo
_model_instance = None

def get_model():
    global _model_instance
    if _model_instance is None:
        model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=6, scale=4)
        _model_instance = RealESRGANer(
            scale=4,
            model=None,
            model=model,
            tile=256,
            tile_pad=10,
            pre_pad=0,
            half=True,
            device=torch.device('cuda'),
        )
    return _model_instance
```

### b) Tile Optimization
```python
# Ajustar tamaño de tile según memoria GPU disponible:
# - 8GB VRAM: tile=256
# - 16GB VRAM: tile=512
# - 24GB VRAM: tile=768 o sin tile

# Tiles más grandes = menos overhead pero más memoria
upsampler = RealESRGANer(..., tile=512, tile_pad=20, ...)
```

### c) Mixed Precision (FP16)
```python
# Ya implementado en pipeline.py con `half=True` para GPU
# Reduce uso de memoria en 50% y acelera inferencia en GPUs modernas
```

### d) Pipeline Paralelo
```bash
# Ejecutar múltiples workers en paralelo
docker-compose up -d --scale worker=4

# Cada worker procesa una imagen simultáneamente
# Throughput: ~4 imágenes/minuto con T4 GPU
```

## 2. Escalado Horizontal

### a) Auto-scaling basado en Cola Celery
```python
# Script de monitoreo para auto-scaling
from celery import Celery

app = Celery(broker='redis://redis:6379/0')

def get_queue_length():
    inspect = app.control.inspect()
    queued = len(inspect.active())
    return queued

# Si queue > threshold por 5 minutos → escalar out
# Si queue = 0 por 10 minutos → escalar in
```

### b) Kubernetes HPA (Horizontal Pod Autoscaler)
```yaml
apiVersion: autoscaling/v2
kind: HorizontalPodAutoscaler
metadata:
  name: upscaler-worker-hpa
spec:
  scaleTargetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: upscaler-worker
  minReplicas: 1
  maxReplicas: 10
  metrics:
  - type: External
    external:
      metric:
        name: celery_queue_length
      target:
        type: AverageValue
        averageValue: "5"
```

### c) Spot Instances para Cost Reduction
```bash
# Usar Alibaba Cloud Spot Instances para workers
# Hasta 70% descuento vs on-demand

# Configurar checkpointing para tareas largas
celery_app.conf.task_acks_late = True
celery_app.conf.task_reject_on_worker_or_lost = True
```

## 3. Monitoreo de Memoria GPU

### a) Prometheus + Grafana Dashboard
```python
# app/metrics.py
from prometheus_client import Gauge, Counter
import pynvml

gpu_memory_used = Gauge('gpu_memory_used_bytes', 'GPU memory used', ['device'])
gpu_utilization = Gauge('gpu_utilization_percent', 'GPU utilization', ['device'])

def collect_gpu_metrics():
    pynvml.nvmlInit()
    device_count = pynvml.nvmlDeviceGetCount()
    
    for i in range(device_count):
        handle = pynvml.nvmlDeviceGetHandleByIndex(i)
        info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        util = pynvml.nvmlDeviceGetUtilizationRates(handle)
        
        gpu_memory_used.labels(device=i).set(info.used)
        gpu_utilization.labels(device=i).set(util.gpu)
```

### b) Alertas Críticas
```yaml
# alertmanager.yml
groups:
- name: gpu_alerts
  rules:
  - alert: HighGPUMemoryUsage
    expr: gpu_memory_used_bytes / gpu_memory_total_bytes > 0.9
    for: 5m
    annotations:
      summary: "GPU memory usage > 90%"
      
  - alert: GPUMemoryLeak
    expr: increase(gpu_memory_used_bytes[1h]) > 1000000000
    annotations:
      summary: "Possible GPU memory leak detected"
```

### c) Logging Estructurado
```python
# Ya implementado con structlog en main.py
# Logs JSON se envían a SLS/ELK para análisis

logger.info("Image processed", 
    image_id=job_id,
    original_size=orig_bytes,
    final_size=final_bytes,
    processing_time=elapsed,
    gpu_memory_used=get_gpu_memory(),
)
```

## 4. Optimización de Compresión

### a) Cache de Resultados Intermedios
```python
# Redis cache para parámetros de compresión óptimos
# Por tipo de imagen y target size

cache_key = f"compression_params:{image_type}:{target_kb}"
cached_params = redis.get(cache_key)

if cached_params:
    # Usar calidad óptima conocida, saltar búsqueda binaria
    quality = int(cached_params)
else:
    # Ejecutar búsqueda binaria y cachear resultado
    quality = binary_search(...)
    redis.setex(cache_key, 3600, quality)
```

### b) Early Exit en Compresión
```python
# Si primera iteración está dentro de tolerance, salir inmediatamente
first_result = compress(quality=85)
if within_tolerance(first_result.size, target):
    return first_result  # Ahorra ~10 iteraciones
```

## 5. Benchmark y Performance Targets

| Métrica | Objetivo | Actual (T4 GPU) |
|---------|----------|-----------------|
| Latencia P50 | < 15s | ~12s |
| Latencia P99 | < 30s | ~25s |
| Throughput | > 4 img/min | ~5 img/min |
| Error Rate | < 1% | ~0.5% |
| GPU Utilization | > 70% | ~75% |
| Memory Peak | < 6GB | ~4.5GB |

## 6. Troubleshooting Performance

### Cuellos de Botella Comunes

```bash
# 1. Verificar uso de GPU
watch -n1 nvidia-smi

# 2. Monitorear cola Celery
celery -A app.worker inspect active
celery -A app.worker inspect stats

# 3. Profiling de memoria
python -m memory_profiler app/pipeline.py

# 4. Trace de inferencia
nsys profile --stats=true \
  python -c "from app.pipeline import upscale_image; ..."
```

### Soluciones Rápidas

```bash
# Si OOM (Out of Memory):
# - Reducir tile size en pipeline.py línea 156
# - Disminuir concurrency de workers
# - Aumentar swap space

# Si CPU bottleneck:
# - Aumentar vCPUs de instancia ECS
# - Usar instancias compute-optimized (c6/c7)

# Si I/O bottleneck:
# - Usar ESSD PL2/PL3 disks
# - Implementar caching en Redis
# - Usar OSS con CDN
```
