# Guía de Despliegue en Alibaba Cloud ECS + OSS

## Arquitectura del Sistema

```
┌─────────────────┐     ┌──────────────┐     ┌─────────────┐
│   Client API    │────▶│  FastAPI     │────▶│   Redis     │
│                 │     │  (Port 8000) │     │   Broker    │
└─────────────────┘     └──────────────┘     └─────────────┘
                               │                    │
                               ▼                    ▼
                        ┌──────────────┐     ┌─────────────┐
                        │   Celery     │     │   Alibaba   │
                        │   Worker     │────▶│   Cloud OSS │
                        └──────────────┘     └─────────────┘
```

## Prerrequisitos

1. **Cuenta de Alibaba Cloud** con permisos para:
   - ECS (Elastic Compute Service)
   - OSS (Object Storage Service)
   - VPC (Virtual Private Cloud)

2. **Recursos necesarios**:
   - Instancia ECS con GPU (recomendado: gn6i/gn7i series)
   - Bucket OSS para almacenamiento
   - Security Group configurado

## Paso 1: Configurar ECS Instance

### 1.1 Crear Instancia ECS

```bash
# Especificaciones recomendadas mínimas:
# - CPU: 4 vCPU
# - RAM: 16 GB
# - GPU: NVIDIA T4 o superior (para inferencia rápida)
# - Disco: 100 GB SSD mínimo
# - OS: Ubuntu 22.04 LTS
```

### 1.2 Conectar y Actualizar

```bash
ssh root@<ecs-public-ip>

# Actualizar sistema
apt update && apt upgrade -y

# Instalar Docker
curl -fsSL https://get.docker.com | sh
systemctl enable docker
systemctl start docker

# Instalar Docker Compose
curl -L "https://github.com/docker/compose/releases/download/v2.24.0/docker-compose-$(uname -s)-$(uname -m)" \
  -o /usr/local/bin/docker-compose
chmod +x /usr/local/bin/docker-compose

# Instalar NVIDIA Container Toolkit (si usa GPU)
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -s -L https://nvidia.github.io/libnvidia-container/gpgkey | apt-key add -
curl -s -L https://nvidia.github.io/libnvidia-container/$distribution/libnvidia-container.list | \
  tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
apt update && apt install -y nvidia-container-toolkit
systemctl restart docker
```

## Paso 2: Configurar OSS Bucket

### 2.1 Crear Bucket OSS

```bash
# Desde Alibaba Cloud Console:
# 1. Ir a OSS → Create Bucket
# 2. Nombre: image-upscaler-results
# 3. Región: Same as ECS (minimiza latencia)
# 4. ACL: Private (usamos URLs firmadas)
# 5. Lifecycle: Expiración automática a los 7 días
```

### 2.2 Obtener Credenciales

```bash
# En RAM Console, crear AccessKey:
# 1. Ir a RAM → Users → Create User
# 2. Programmatic access only
# 3. Adjuntar política: AliyunOSSFullAccess
# 4. Guardar AccessKey ID y Secret
```

## Paso 3: Desplegar Aplicación

### 3.1 Clonar/Transferir Código

```bash
cd /opt
git clone <repository-url> image-upscaler
cd image-upscaler
```

### 3.2 Configurar Variables de Entorno

```bash
# Crear archivo .env
cat > .env << ENVEOF
# API Settings
API_HOST=0.0.0.0
API_PORT=8000

# Redis
CELERY_BROKER_URL=redis://redis:6379/0
CELERY_RESULT_BACKEND=redis://redis:6379/0

# OSS Configuration
OSS_ENABLED=true
OSS_ENDPOINT=oss-cn-hangzhou.aliyuncs.com
OSS_ACCESS_KEY_ID=<tu-access-key-id>
OSS_ACCESS_KEY_SECRET=<tu-access-key-secret>
OSS_BUCKET_NAME=image-upscaler-results
OSS_EXPIRATION_HOURS=24

# GPU Settings
FORCE_CPU=false

# Logging
LOG_LEVEL=INFO
LOG_FORMAT=json
ENVEOF
```

### 3.3 Construir y Ejecutar

```bash
# Construir imágenes
docker-compose build

# Iniciar servicios
docker-compose up -d

# Verificar estado
docker-compose ps
docker-compose logs -f api
docker-compose logs -f worker
```

## Paso 4: Configurar Security Group

```bash
# En ECS Console → Security Groups:
# Inbound Rules:
# - Puerto 8000 (HTTP) - Restrict to your IP or use SLB
# - Puerto 22 (SSH) - Restrict to admin IPs
# - Puerto 6379 - NO exponer públicamente
```

## Paso 5: Configurar SLB (Opcional pero Recomendado)

```bash
# Server Load Balancer:
# 1. Crear instancia SLB
# 2. Configurar listener puerto 80/443
# 3. Backend server: ECS instance, puerto 8000
# 4. Habilitar HTTPS con certificado SSL
```

## Paso 6: Monitoreo y Logs

### 6.1 CloudMonitor

```bash
# Configurar alarmas en CloudMonitor:
# - CPU Usage > 80%
# - Memory Usage > 85%
# - Disk Usage > 90%
# - GPU Utilization > 90%
```

### 6.2 Logs Centralizados

```bash
# Opción 1: SLS (Simple Log Service)
# Instalar Logtail agent
# Configurar colección de logs de Docker

# Opción 2: ELK Stack
docker run -d --name elk elasticsearch:8.11.0
# ... configuración completa ELK
```

## Escalado Horizontal

### Agregar Más Workers

```bash
# Editar docker-compose.yml:
worker:
  deploy:
    replicas: 3  # Ajustar según carga

# O ejecutar múltiples workers manualmente:
docker-compose up -d --scale worker=3
```

### Auto-scaling con ESS

```bash
# Elastic Scaling Service:
# 1. Crear Scaling Group
# 2. Configurar reglas basadas en:
#    - CPU > 70% → Scale out
#    - CPU < 30% → Scale in
# 3. Min/Max instances: 1/10
```

## Backup y Recovery

### Backup de Configuración

```bash
# Script de backup diario
#!/bin/bash
tar -czf /backup/config-$(date +%Y%m%d).tar.gz \
  /opt/image-upscaler/.env \
  /opt/image-upscaler/docker-compose.yml
# Upload to OSS for safekeeping
```

## Troubleshooting

### Problemas Comunes

```bash
# Worker no procesa tareas
docker-compose logs worker
# Verificar conexión Redis
docker-compose exec redis redis-cli ping

# Error de GPU
nvidia-smi  # Verificar drivers
docker run --gpus all nvidia/cuda:12.0-base nvidia-smi

# Memoria insuficiente
docker stats
# Reducir tile size en pipeline.py o aumentar RAM
```

## Costos Estimados (Región Hangzhou)

| Recurso | Especificación | Costo Mensual |
|---------|---------------|---------------|
| ECS | gn6i.c2xlarge (T4, 8 vCPU, 32GB) | ~$350 USD |
| OSS | 100 GB almacenamiento | ~$2.5 USD |
| OSS | 500 GB tráfico salida | ~$60 USD |
| SLB | Performance guaranteed | ~$20 USD |
| **Total** | | **~$432 USD/mes** |

## Optimización de Costos

1. Usar instancias preemptibles para workers (hasta 70% ahorro)
2. Configurar lifecycle policies en OSS
3. Usar CDN para distribución de resultados
4. Implementar auto-scaling basado en demanda
