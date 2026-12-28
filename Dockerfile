# ----------Stage 1: сборка Python-зависимостей----------
# llama-cpp-python в PyPI приезжает как исходники и компилируется из них,
# поэтому строителю нужен компилятор. В multi-stage-сборке он остаётся
# только в слое-строителе и в финальный образ не попадает вовсе.
FROM python:3.12-slim AS builder

# Диаризация (разделение по голосам) выключена по умолчанию: она требует
# torch, который на Linux из PyPI тянет CUDA-зависимости на ~3 ГБ. Для
# сборки с диаризацией: docker compose build --build-arg WITH_DIARIZE=true
ARG WITH_DIARIZE=false

RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir --prefix=/install -r /tmp/requirements.txt

COPY requirements-diarize.txt /tmp/requirements-diarize.txt
# Сначала torch и torchcodec CPU-сборок из официального индекса PyTorch
# (иначе приедут CUDA-варианты с PyPI: torch с nvidia-* на ~5 ГБ, а
# torchcodec 1.0 с PyPI слинкован с CUDA-torch и не грузится на CPU-сборке
# torch - pyannote при каждом импорте печатает «torchcodec is not installed
# correctly»). PYTHONPATH здесь обязателен: pip видит уже установленные
# пакеты только через sys.path, а пакеты, поставленные с --prefix=/install,
# туда сами не попадают - без этой строки pip «не знает» про уже установленный
# torch и тянет его заново с PyPI в CUDA-варианте. Путь к site-packages
# ищем через find, а не вычисляем из sysconfig: раскладку --prefix pip
# считает по своей схеме, и она может не совпадать с дефолтной (именно это
# и давало CUDA-torch).
RUN if [ "$WITH_DIARIZE" = "true" ]; then \
        pip install --no-cache-dir --prefix=/install torch torchaudio torchcodec \
            --index-url https://download.pytorch.org/whl/cpu; \
        export PYTHONPATH="$(find /install -type d -name site-packages | head -n1)"; \
        pip install --no-cache-dir --prefix=/install pyannote.audio; \
        # torchcodec 1.0 с PyPI слинкован с CUDA-torch и не грузится на CPU-сборке \
        # torch (pyannote печатает «torchcodec is not installed correctly»). \
        # Ставим CPU-сборку поверх, из индекса PyTorch. \
        pip install --no-cache-dir --prefix=/install --force-reinstall --no-deps \
            torchcodec --index-url https://download.pytorch.org/whl/cpu; \
        python -c "import torch; v = torch.__version__; assert 'cu' not in v, 'torch ' + v + ': приехала CUDA-сборка - образ потянет гигабайты nvidia-*'"; \
        python -c "import torchcodec" || (echo 'torchcodec не импортируется - проверьте сборку' && exit 1); \
    fi

# ----------Stage 2: рантайм----------
FROM python:3.12-slim

ARG WITH_DIARIZE=false

# libgomp1 - OpenMP runtime: скомпилированный в stage-строителе libllama.so
# (llama-cpp-python) слинкован с libgomp, а в slim-базе его нет - без этого
# пакета /polish падает с "libgomp.so.1: cannot open shared object file".
# ffmpeg нужен только с диаризацией: torchcodec (зависимость pyannote.audio)
# на Linux требует системных shared-библиотек FFmpeg - без них его .so не
# загружается и pyannote при каждом импорте печатает предупреждение. само
# распознавание от него не зависит (faster-whisper декодирует через PyAV).
RUN apt-get update \
    && if [ "$WITH_DIARIZE" = "true" ]; then \
         apt-get install -y --no-install-recommends libgomp1 ffmpeg; \
       else \
         apt-get install -y --no-install-recommends libgomp1; \
       fi \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/models \
    WHISPER_MODEL=small \
    WHISPER_DEVICE=cpu \
    WHISPER_COMPUTE=int8 \
    WHISPER_DIARIZE=false

WORKDIR /app

# Только собранные пакеты из stage-строителя: ни компилятора, ни apt-кэша
# в финальном образе нет. Слой с зависимостями кэшируется и не
# пересобирается при каждой правке кода.
COPY --from=builder /install /usr/local

COPY server.py .
COPY static/ static/

EXPOSE 8000

# Кэш моделей Hugging Face живёт в томе /models и переживает
# пересборку и пересоздание контейнера.
VOLUME /models

# Проверка живости с учётом BASE_PATH: путь берётся из переменной окружения,
# поэтому работает и без префикса, и с ним (BASE_PATH=/whisper -> /whisper/health).
# Exec-форма (JSON-массив) - иначе BuildKit варнит JSONArgsRecommended.
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
  CMD ["python", "-c", "import os, urllib.request; p = os.environ.get('BASE_PATH', '').strip().rstrip('/'); p = ('/' + p) if p and not p.startswith('/') else p; urllib.request.urlopen('http://127.0.0.1:8000' + p + '/health', timeout=5)"]

CMD ["python", "-m", "uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8000"]