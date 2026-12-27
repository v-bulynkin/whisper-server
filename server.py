"""Мини-сервер для расшифровки аудио моделью Whisper (faster-whisper).

Запуск:
    uvicorn server:app --host 0.0.0.0 --port 8000

Переменные окружения:
    BASE_PATH       - URL-суффикс, добавляемый перед всеми путями сервера
                      (например /whisper - тогда интерфейс будет на
                      http://host:8000/whisper/, а API на /whisper/transcribe
                      и т. д.). По умолчанию пусто - пути без префикса.
    WHISPER_MODEL   - tiny | base | small | medium | large-v3 (по умолчанию small)
    WHISPER_LANGUAGE - язык, зафиксированный для всего файла (ru, uk, en, ...).
                          По умолчанию пусто или auto: язык определяется моделью
                          сама (по первым 30 секундам записи). Если задан -
                          детекция не запускается вовсе; любой запрос может
                          переопределить язык query-параметром language.
    WHISPER_DEVICE  - cpu | cuda
    WHISPER_COMPUTE - int8 (для CPU) | float16 (для GPU)
    WHISPER_BATCH_SIZE - авто-режим или число: сколько 30-секундных фрагментов
                          модель декодирует параллельно. "auto" (по умолчанию)
                          вычисляет значение как потоки ЦП // 4 (минимум 1);
                          число фиксирует его явно; "off"/"1" отключает батчинг.

Значения по умолчанию для дробления на сегменты (видно в секции
«Детальные настройки» веб-интерфейса, можно переопределить запросом):
    WHISPER_VAD            - true/false: разбивать ли запись по паузам (по умолчанию true)
    WHISPER_MIN_SILENCE_MS - пауза длиннее этого значения (в мс) становится
                              границей отрезка (по умолчанию 2000)
    WHISPER_COND_PREV      - true/false: учитывать ли уже распознанный текст
                              при декодировании (по умолчанию true)
    WHISPER_SHORT_LINES    - true/false: отдавать ли пословные таймстемпы
                              (нужны для коротких строк субтитров; по умолчанию true)

Постобработка расшифровки: вычитку явных ошибок распознавания выполняет
вторая, небольшая LLM (эндпоинт /polish и кнопка «Вычитать и разбить на
абзацы» в веб-интерфейсе), а разбивку на абзацы по смыслу - эвристика
(она детерминированна и не зависит от размера модели).
    WHISPER_POLISH         - true/false: вычитка ошибок второй LLM (по умолчанию true)
    WHISPER_PARAGRAPHS     - true/false: разбивка текста на абзацы (по умолчанию true)
    WHISPER_POLISH_MODEL   - репозиторий Hugging Face с GGUF-моделью или путь
                             к локальному .gguf (по умолчанию
                             unsloth/gemma-3-4b-it-GGUF)
    WHISPER_POLISH_FILE    - имя файла GGUF в репозитории (по умолчанию
                             gemma-3-4b-it-Q4_K_M.gguf)
    WHISPER_POLISH_CHUNK   - максимальный размер куска текста в знаках, подаваемого
                             LLM за один раз (по умолчанию 5000)
    WHISPER_POLISH_THREADS - число потоков ЦП для llama.cpp (по умолчанию все)
"""
import itertools
import json
import logging
import os
import re
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse, StreamingResponse
from faster_whisper import BatchedInferencePipeline, WhisperModel

MODEL_SIZE = os.getenv("WHISPER_MODEL", "small")
DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE", "int8")
STATIC_DIR = Path(__file__).resolve().parent / "static"

# URL-суффикс: если задан (например BASE_PATH=/whisper), все пути сервера
# получают этот префикс: /whisper/, /whisper/stream, /whisper/health и т. д.
# Нормализуем: ведущий слэш есть, хвостовой слэча нет; пусто = без префикса.
BASE_PATH = os.getenv("BASE_PATH", "").strip()
if BASE_PATH:
    if not BASE_PATH.startswith("/"):
        BASE_PATH = "/" + BASE_PATH
    BASE_PATH = BASE_PATH.rstrip("/")


def _env_bool(name: str, default: bool) -> bool:
    val = os.getenv(name)
    if val is None or not val.strip():
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


# Значения по умолчанию дробления на сегменты. Переопределяются переменными
# окружения при запуске; веб-интерфейс берёт их же из /config при загрузке
# страницы, а любой клиент может подставить свои в query-параметрах запроса.
# Язык по умолчанию: пусто или auto = определить автоматически (по первым 30
# секундам). Если задан (например WHISPER_LANGUAGE=ru), детекция языка не
# запускается - это надёжнее для близких языков (русский/украинский), где
# детектор путается.
LANGUAGE_DEFAULT = os.getenv("WHISPER_LANGUAGE", "").strip().lower() or None
if LANGUAGE_DEFAULT == "auto":
    LANGUAGE_DEFAULT = None

VAD_DEFAULT = _env_bool("WHISPER_VAD", True)
MIN_SILENCE_MS_DEFAULT = max(0, int(os.getenv("WHISPER_MIN_SILENCE_MS", "2000")))
COND_PREV_DEFAULT = _env_bool("WHISPER_COND_PREV", True)
SHORT_LINES_DEFAULT = _env_bool("WHISPER_SHORT_LINES", True)

# Постобработка расшифровки второй, небольшой LLM: Gemma 3 4B Instruct
# (4B параметров) в квантовании Q4_K_M весит ~2.5 ГБ и на CPU выдаёт
# десетки токенов в секунду. Исправляет явные ошибки распознавания; абзацы
# по смыслу добавляет эвристика ниже. Модель скачивается автоматически в кэш
# Hugging Face при первом обращении к /polish.
POLISH_ENABLED = _env_bool("WHISPER_POLISH", True)
PARAGRAPHS_ENABLED = _env_bool("WHISPER_PARAGRAPHS", True)
POLISH_MODEL = os.getenv("WHISPER_POLISH_MODEL", "unsloth/gemma-3-4b-it-GGUF").strip()
POLISH_FILE = os.getenv("WHISPER_POLISH_FILE", "gemma-3-4b-it-Q4_K_M.gguf").strip()
# Куски для вычитки: размер в СЛОВАХ (не знаках) - так проще прикинуть,
# сколько текста влезает в контекст модели. Граница куска всегда по концу
# предложения. Переопределяется через WHISPER_POLISH_CHUNK.
POLISH_CHUNK_WORDS = max(50, int(os.getenv("WHISPER_POLISH_CHUNK", "450")))
POLISH_THREADS = max(1, int(os.getenv("WHISPER_POLISH_THREADS", str(os.cpu_count() or 4))))


def _auto_batch_size() -> int:
    """Сколько фрагментов декодировать параллельно в режиме "auto".

    Зависит от числа потоков ЦП: на замерах faster-whisper выигрыш наступает
    уже при batch_size=4, дальше почти не растёт, а память только тратится.
    Формула потоки // 4 даёт эти самые 4 на 16-поточной машине и адекватные
    значения на машинах поменьше.
    """
    return max(1, (os.cpu_count() or 4) // 4)


BATCH_SIZE_ENV = os.getenv("WHISPER_BATCH_SIZE", "auto").strip().lower()
BATCH_SIZE_DEFAULT = _auto_batch_size() if BATCH_SIZE_ENV in ("", "auto") else (
    1 if BATCH_SIZE_ENV in ("off", "0", "none") else max(1, int(BATCH_SIZE_ENV)))

model: Optional[WhisperModel] = None
pipeline: Optional[BatchedInferencePipeline] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model, pipeline
    # Модель грузится один раз при старте сервера, а не на каждый запрос. Если
    # её нет в локальном кэше, скачивание идёт в фоновом потоке с отслеживанием
    # прогресса: сервер сразу начинает принимать запросы, а веб-интерфейс
    # показывает ход загрузки - поэтому таймаут реверс-прокси при первом
    # запуске не возникает.
    repo = _whisper_repo_id()
    cached = repo is not None and _hf_cached(repo, "model.bin")
    if repo and not cached:
        log.info("Модель Whisper %r не найдена в локальном кэше - "
                 "начинается фоновое скачивание с Hugging Face (%s); "
                 "прогресс виден в веб-интерфейсе", MODEL_SIZE, repo)
        _ensure_whisper_download()
    else:
        t0 = time.time()
        model = WhisperModel(MODEL_SIZE, device=DEVICE, compute_type=COMPUTE_TYPE)
        # Пайплайн батчинга - тонкая обёртка над той же моделью; если batch_size=1,
        # он просто не используется.
        pipeline = BatchedInferencePipeline(model)
        log.info("Модель Whisper %r загружена (%.1f с)", MODEL_SIZE, time.time() - t0)
    # Модель вычитки тоже скачивается в фоне при старте: когда пользователь
    # нажмёт кнопку «Вычитать и разбить на абзацы», она обычно уже в кэше.
    if POLISH_ENABLED and not _polish_is_local() \
            and not _hf_cached(POLISH_MODEL, POLISH_FILE):
        log.info("Модель для вычитки %s (%s) не найдена в локальном кэше - "
                 "начинается фоновое скачивание с Hugging Face...",
                 POLISH_MODEL, POLISH_FILE)
        _ensure_polish_download()
    yield
    model = None
    pipeline = None


class _HealthyAccessFilter(logging.Filter):
    """Убирает из access-лога uvicorn успешные проверки /health.

    Docker-HEALTHCHECK долбит их каждые 30 секунд, и в логах контейнера
    копятся одинаковые 200-строки, заглушая всё остальное. Фильтр
    отбрасывает только успешные (2xx) запросы к пути, оканчивающемуся
    на /health; всё прочее (включая 404 и другие эндпоинты) проходит.
    """
    def filter(self, record: logging.LogRecord) -> bool:
        args = record.args
        # uvicorn логирует как '%s - "%s %s HTTP/%s" %d':
        # args = (client, method, path, http_version, status)
        if isinstance(args, tuple) and len(args) >= 5:
            path, status = args[2], args[4]
            if isinstance(status, int) and 200 <= status < 300 \
                    and str(path).endswith("/health"):
                return False
        return True


logging.getLogger("uvicorn.access").addFilter(_HealthyAccessFilter())

# Собственный логгер сервера: uvicorn настраивает логирование только для своих
# logger'ов, поэтому этому добавляем вывод в stderr (в Docker-логах видно).
log = logging.getLogger("whisper")
if not log.handlers:
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(asctime)s %(levelname)s: %(message)s",
                                      datefmt="%Y-%m-%d %H:%M:%S"))
    log.addHandler(_h)
log.setLevel(logging.INFO)


def _hf_cached(repo_id: str, filename: str) -> bool:
    """Есть ли файл модели в локальном кэше Hugging Face."""
    try:
        from huggingface_hub import try_to_load_from_cache
        return isinstance(try_to_load_from_cache(repo_id=repo_id, filename=filename), str)
    except Exception:
        return False


def _whisper_repo_id() -> Optional[str]:
    """Репозиторий Hugging Face для WHISPER_MODEL, если это известная модель.

    faster-whisper сам сопоставляет короткие имена (tiny, small, turbo...) с
    репозиториями; для произвольных строк с «/» считаем их идентификаторами
    репозитория. Для локальных путей/неизвестных имён возвращаем None - тогда
    проверку кэша пропускаем.
    """
    try:
        from faster_whisper.utils import _MODELS
        if MODEL_SIZE in _MODELS:
            return _MODELS[MODEL_SIZE]
    except Exception:
        pass
    if "/" in MODEL_SIZE and not os.path.exists(MODEL_SIZE):
        return MODEL_SIZE
    return None


# ---------- Отслеживание скачивания моделей: прогресс и heartbeat ----------

_BAR_IDS = itertools.count()
_DOWNLOADS: dict = {}
_DOWNLOADS_LOCK = threading.Lock()
# Счётчик последовательных неудачных попыток скачивания по метке: если
# сеть отвалилась совсем, клиент должен увидеть ошибку, а не висеть в
# «0% вечно». Успешная скачивание обнуляет счётчик.
_DOWNLOAD_FAILURES: dict = {}
MAX_CONSECUTIVE_FAILURES = 5


def _note_failure(label: str) -> int:
    with _DOWNLOADS_LOCK:
        _DOWNLOAD_FAILURES[label] = _DOWNLOAD_FAILURES.get(label, 0) + 1
        return _DOWNLOAD_FAILURES[label]


def _note_success(label: str) -> None:
    with _DOWNLOADS_LOCK:
        _DOWNLOAD_FAILURES.pop(label, None)
# Как часто (секунды) отдавать строку прогресса, пока модель скачивается.
# Этот интервал заодно служит heartbeat для реверс-прокси: пока строки
# идут, соединение не простаивает, и никакой таймаут прокси (даже дефолтные
# 50 секунд HAProxy) не рвёт его.
DOWNLOAD_POLL_SEC = 2.0


class _DownloadState:
    """Прогресс скачивания одной модели: объёмы, байты, ошибка.

    Байты считаются ПОКАТНО на каждый бар huggingface_hub, а итоговый прогресс
    - максимум по барам: HF в некоторых сценариях (xet-закачка внутри
    snapshot_download) проводит одни и те же байты через два барта одновременно,
    и суммирование вдвое завысило бы прогресс. Общий объём (total) берётся не из
    баров, а из метаданных репозитория Hugging Face (_repo_total_bytes): у
    Transfer-бара хранилище total подгоняется под уже скачанное и правде не
    соответствует.
    """

    def __init__(self, label: str):
        self.label = label
        self._lock = threading.Lock()
        self._bars: dict = {}  # bar_id -> байты, учтённые этим баром
        self._total = 0
        self.error: Optional[BaseException] = None
        self.finished = threading.Event()

    def add_bytes(self, bar_id: int, n: int) -> None:
        with self._lock:
            self._bars[bar_id] = self._bars.get(bar_id, 0) + int(n)

    def set_total(self, n: int) -> None:
        with self._lock:
            self._total = max(self._total, int(n))

    def fail(self, exc: BaseException) -> None:
        with self._lock:
            self.error = exc
        # Разблокировать всех, кто ждёт этой загрузки (/polish, /stream): без
        # этого при ошибке скачивания они висели бы вечность.
        self.finished.set()

    def finish(self) -> None:
        self.finished.set()

    @property
    def downloaded(self) -> int:
        with self._lock:
            return max(self._bars.values()) if self._bars else 0

    @property
    def total(self) -> int:
        with self._lock:
            return self._total

    @property
    def percent(self) -> float:
        t = self.total
        return 100.0 * self.downloaded / t if t else 0.0


def _repo_total_bytes(repo_id: str, patterns: list) -> int:
    """Суммарный размер файлов репозитория Hugging Face, подходящих под маски.

    Один запрос к API при старте скачивания - даёт клиенту честный процент.
    Если API недоступен (офлайн, лимиты), возвращаем 0: прогресс тогда
    показывается только в байтах, но не ломается.
    """
    try:
        import fnmatch
        from huggingface_hub import HfApi
        info = HfApi().model_info(repo_id, files_metadata=True)
        total = 0
        for sib in info.siblings:
            name = sib.rfilename
            if any(fnmatch.fnmatch(name, p) for p in patterns):
                total += getattr(sib, "size", 0) or 0
        return total
    except Exception:
        return 0


def _make_hub_progress_class(state: _DownloadState):
    """Создаёт для huggingface_hub класс прогресс-бара, привязанный к state.

    Наследуемся от настоящего tqdm: huggingface_hub 2.x обращается к бару
    довольно требовательно (.format_dict, .set_description_str, .set_postfix_str
    и т.д.) - настоящий tqdm guaranteeует все эти атрибуты, и никакой
    несовместимости не будет. Свой update() только учитывает байты в state
    (поканно на бар; итоговый прогресс - максимум по барам, см. _DownloadState).

    Метод update_transfer определён намеренно: его наличие сообщает xet-загрузчику
    HF, что надо использовать один бар на файл вместо двух зеркальных.
    """
    try:
        from tqdm import tqdm as _TqdmBase
    except ImportError:
        _TqdmBase = object

    class _HubProgress(_TqdmBase):
        def __init__(self, *args, **kwargs):
            self._state = state
            self._bar_id = next(_BAR_IDS)
            if _TqdmBase is not object:
                # HF для tqdm-подклассов внедряет kwargs name/disable; ванильный
                # tqdm на name падает с TqdmKeyError - гасим его здесь.
                kwargs.pop("name", None)
                kwargs.setdefault("disable", True)  # не мешаем логам сервера
                super().__init__(*args, **kwargs)
            else:
                self.total = int(kwargs.get("total") or 0)
                self.n = 0
                self.desc = kwargs.get("desc") or ""

        def update(self, n=1):
            if _TqdmBase is not object:
                try:
                    super().update(n)
                except Exception:
                    pass
            self._state.add_bytes(self._bar_id, n)

        def update_transfer(self, n=1):
            # xet: сетевые байты дублируют обычные - не считаем их вторым
            # разом (максимум по барам в _DownloadState и так бы справился,
            # но здесь мы гасим дубль на входе).
            pass

        def set_transfer_postfix_str(self, *args, **kwargs):
            # В агрегированном режиме xet-репортёр huggingface_hub 2.8.0
            # вызывает этот метод на баре, но в самом tqdm его нет -
            # без заглушки в логах печатается AttributeError (само
            # скачивание не ломается, исключение глотает загрузчик).
            # Бар у нас отключён (disable=True), поэтому no-op.
            pass

        def refresh(self):
            pass

        def close(self):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    return _HubProgress


def _spawn_download_thread(label: str, state: _DownloadState, fn) -> None:
    """Запускает fn(state) в фоновом демон-потоке, логируя успех/ошибку."""
    def runner():
        try:
            fn(state)
        except BaseException as e:
            n = _note_failure(label)
            state.fail(e)
            log.error("Не удалось скачать модель %r (попытка %d): %s: %s",
                      label, n, e.__class__.__name__, e)
        else:
            _note_success(label)
            state.finish()
            log.info("Модель %r скачана успешно", label)
    threading.Thread(target=runner, daemon=True,
                     name=f"download-{label}").start()


def _start_download(label: str, fn) -> _DownloadState:
    """Идемпотентный запуск скачивания по метке.

    Если скачивание с этой меткой уже идёт - возвращает существующее состояние;
    если предыдущая попытка упала с ошибкой - начинает новую (повторный запрос
    из веб-интерфейса служит повторной попыткой).
    """
    with _DOWNLOADS_LOCK:
        st = _DOWNLOADS.get(label)
        if st is not None and st.error is None:
            return st  # скачивание идёт или уже завершено
        st = _DownloadState(label)
        _DOWNLOADS[label] = st
    _spawn_download_thread(label, st, fn)
    return st


def _ensure_whisper_download() -> Optional[_DownloadState]:
    """Следит, чтобы модель Whisper скачивалась (в фоне); state или None.

    None означает, что скачивать нечего: модель уже в кэше либо WHISPER_MODEL -
    локальный путь/неизвестное имя (там faster-whisper разбирается сам).
    """
    repo = _whisper_repo_id()
    if repo is None:
        return None
    with _DOWNLOADS_LOCK:
        st = _DOWNLOADS.get("whisper")
        if st is not None and st.error is None:
            return st  # идёт или завершено
        if st is None and _hf_cached(repo, "model.bin"):
            return None
    return _start_download("whisper", _load_whisper_background)


# Какие файлы модели тянуть с HF: тот же набор, что у faster_whisper.utils.download_model.
_WHISPER_ALLOW_PATTERNS = ["config.json", "preprocessor_config.json",
                            "model.bin", "tokenizer.json", "vocabulary.*"]


def _load_whisper_background(state: _DownloadState) -> None:
    """Скачивает модель Whisper с отслеживанием прогресса и грузит в глобальные.

    Набор файлов такой же, как у faster_whisper.utils.download_model; после
    скачивания каталог передаётся в WhisperModel напрямую, поэтому тот второй
    раз в сеть не обращается.
    """
    global model, pipeline
    from huggingface_hub import snapshot_download
    state.set_total(_repo_total_bytes(_whisper_repo_id(), _WHISPER_ALLOW_PATTERNS))
    local_dir = snapshot_download(
        repo_id=_whisper_repo_id(),
        allow_patterns=_WHISPER_ALLOW_PATTERNS,
        tqdm_class=_make_hub_progress_class(state))
    model = WhisperModel(local_dir, device=DEVICE, compute_type=COMPUTE_TYPE)
    pipeline = BatchedInferencePipeline(model)


def _polish_is_local() -> bool:
    """WHISPER_POLISH_MODEL - это путь к локальному .gguf (а не репозиторий)?"""
    return Path(POLISH_MODEL).suffix.lower() == ".gguf"


def _ensure_polish_download() -> Optional[_DownloadState]:
    """Следит, чтобы модель вычитки скачивалась (в фоне); state или None."""
    if _polish_is_local():
        return None
    if _hf_cached(POLISH_MODEL, POLISH_FILE):
        return None
    return _start_download("polish", _download_polish_background)


def _download_polish_background(state: _DownloadState) -> None:
    from huggingface_hub import hf_hub_download
    state.set_total(_repo_total_bytes(POLISH_MODEL, [POLISH_FILE]))
    hf_hub_download(repo_id=POLISH_MODEL, filename=POLISH_FILE,
                    tqdm_class=_make_hub_progress_class(state))


def _download_lines(state: _DownloadState, what: str, model_name: str):
    """NDJSON-строки с ходом скачивания; при ошибке бросает RuntimeError.

    Строка отдаётся каждые DOWNLOAD_POLL_SEC даже если ничего не скачалось -
    это heartbeat: соединение с реверс-прокси не простаивает, и никакой его
    таймаут не рвёт ответ во время долгой загрузки модели.
    """
    while not state.finished.is_set():
        if state.error is not None:
            raise RuntimeError(f"не удалось скачать модель {model_name}: {state.error}")
        if _DOWNLOAD_FAILURES.get(state.label, 0) >= MAX_CONSECUTIVE_FAILURES:
            raise RuntimeError(f"модель {model_name} не удаётся скачать "
                              f"({MAX_CONSECUTIVE_FAILURES} попыток подряд) - проверьте сеть")
        yield _ndjson({"type": "download", "what": what, "model": model_name,
                       "downloaded": state.downloaded, "total": state.total,
                       "percent": round(state.percent, 1)})
        time.sleep(DOWNLOAD_POLL_SEC)


def _model_wait_lines():
    """Пока модель Whisper не загружена: строки прогресса + heartbeat.

    Используется в /stream: при первом запуске модель может скачиваться в фоне,
    и клиенту нужно видеть прогресс, а не получать 503 или таймаут прокси.
    """
    while model is None:
        state = _ensure_whisper_download()
        if state is not None:
            if state.error is not None:
                raise RuntimeError(f"не удалось скачать модель Whisper: {state.error}")
            if _DOWNLOAD_FAILURES.get(state.label, 0) >= MAX_CONSECUTIVE_FAILURES:
                raise RuntimeError("модель Whisper не удаётся скачать "
                                  f"({MAX_CONSECUTIVE_FAILURES} попыток подряд) - проверьте сеть")
            yield _ndjson({"type": "download", "what": "whisper", "model": MODEL_SIZE,
                           "downloaded": state.downloaded, "total": state.total,
                           "percent": round(state.percent, 1)})
        else:
            # Скачивание не отслеживается (локальный путь) - модель грузится;
            # строку-heartbeat всё равно отдаём, чтобы прокси не резал связь.
            yield _ndjson({"type": "download", "what": "whisper", "model": MODEL_SIZE,
                           "downloaded": 0, "total": 0, "percent": None})
        time.sleep(DOWNLOAD_POLL_SEC)


def _model_unavailable_detail() -> str:
    """Пояснение к 503 для нестриминговых эндпоинтов: модель скачивается?"""
    state = _DOWNLOADS.get("whisper")
    if state is not None and state.error is None and not state.finished.is_set():
        return (f"модель Whisper скачивается: {state.percent:.0f}% "
                f"({state.downloaded} из {state.total} байт)")
    return "model is not loaded"


app = FastAPI(title="Whisper mini-server", lifespan=lifespan)


async def _save_upload(file: UploadFile) -> str:
    """Сохраняет загруженный файл во временный и возвращает путь к нему."""
    suffix = os.path.splitext(file.filename or "audio.wav")[1] or ".wav"
    tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False)
    path = tmp.name
    try:
        tmp.write(await file.read())
        tmp.close()
    except BaseException:
        try:
            os.unlink(path)
        except OSError:
            pass
        raise
    return path


def _cleanup(path: str):
    try:
        os.unlink(path)
    except OSError:
        pass


def _resolve_language(value: Optional[str]) -> Optional[str]:
    """Язык запроса -> значение для faster-whisper.

    None (параметр вообще не передан) - берётся дефолт из WHISPER_LANGUAGE;
    пустая строка или «auto» - явное автоопределение, даже если
    WHISPER_LANGUAGE задан; иначе - указанный язык.
    """
    if value is None:
        return LANGUAGE_DEFAULT
    v = value.strip().lower()
    return None if v in ("", "auto") else v


def _resolve_batch_size(value) -> int:
    """Значение batch_size из запроса/окружения -> положительное целое.

    Принимает "auto" (или пустое) - тогда берётся вычисленное по потокам ЦП,
    "off" - батчинг выключен, иначе - явное число.
    """
    if value is None:
        value = BATCH_SIZE_ENV
    s = str(value).strip().lower()
    if s in ("", "auto"):
        return _auto_batch_size()
    if s in ("off", "none", "0"):
        return 1
    try:
        n = int(s)
    except ValueError:
        raise HTTPException(status_code=400,
                            detail=f"batch_size: ожидалось 'auto' или число, получено '{value}'")
    if n < 1:
        raise HTTPException(status_code=400, detail="batch_size должен быть >= 1")
    return n


def _model_params(vad: bool, min_silence_ms: int, cond_prev: bool, words: bool) -> dict:
    """Параметры декодирования для model.transcribe.

    min_silence_ms - пауза, длиннее которой, становится границей сегмента.
    У декламативной/стихотворной речи паузы между словами частые, и маленький
    порог рвёт расшифровку на отдельные слова - порог нужно поднимать.

    cond_prev (condition_on_previous_text) - модель учитывает уже распознанный
    текст при декодировании; на очень длинных файлах ошибки накапливаются, и
    сегментация деградирует. Выключение разрывает эту цепочку.

    words (word_timestamps) - таймстемпы каждого слова. Нужны, чтобы клиент
    мог собрать короткие строки субтитров: одно 30-секундное окно модели -
    это уже длинная реплика, а для SRT обычно хотят строки по 1-2 фразы.
    """
    kw = {"condition_on_previous_text": cond_prev, "word_timestamps": words}
    if not vad:
        kw["vad_filter"] = False
    else:
        kw["vad_filter"] = True
        kw["vad_parameters"] = {"min_silence_duration_ms": max(0, int(min_silence_ms))}
    return kw


def _word_list(seg) -> list:
    return [{"start": w.start, "end": w.end, "word": w.word} for w in (seg.words or [])]


async def _transcribe(file: UploadFile, language: Optional[str], batch_size: int, words: bool, **model_kwargs) -> dict:
    language = _resolve_language(language)
    if model is None:
        raise HTTPException(status_code=503, detail=_model_unavailable_detail())
    path = await _save_upload(file)
    try:
        if batch_size > 1:
            segments, info = pipeline.transcribe(path, language=language,
                                                batch_size=batch_size, **model_kwargs)
        else:
            segments, info = model.transcribe(path, language=language, **model_kwargs)
        collected = []
        for seg in segments:
            entry = {"start": seg.start, "end": seg.end, "text": seg.text}
            if words:
                entry["words"] = _word_list(seg)
            collected.append(entry)
        text = " ".join(e["text"].strip() for e in collected)
        result = {"text": text, "language": info.language, "duration": info.duration}
        if words:
            result["segments"] = collected
        return result
    except Exception as exc:
        # Нераспознанный формат/битый файл - отдаём 400, а не 500.
        raise HTTPException(status_code=400,
                            detail=f"could not decode audio: {exc.__class__.__name__}: {exc}")
    finally:
        _cleanup(path)


@app.get(BASE_PATH + "/health")
def health():
    """Проверка живости. Дополнительно сообщает, готова ли модель и какой
    прогресс скачивания в фоне (если модель ещё качается)."""
    state = _DOWNLOADS.get("whisper")
    download = None
    if state is not None and state.error is None and not state.finished.is_set():
        download = {"downloaded": state.downloaded, "total": state.total,
                    "percent": round(state.percent, 1)}
    return {"status": "ok", "model": MODEL_SIZE,
            "model_ready": model is not None, "download": download}


@app.get(BASE_PATH + "/config")
def get_config():
    """Значения по умолчанию дробления на сегменты - их же показывает UI."""
    return {"vad": VAD_DEFAULT, "min_silence_ms": MIN_SILENCE_MS_DEFAULT,
            "cond_prev": COND_PREV_DEFAULT,
            "short_lines": SHORT_LINES_DEFAULT,
            "batch_size": BATCH_SIZE_DEFAULT, "batch_size_env": BATCH_SIZE_ENV,
            "polish": POLISH_ENABLED,
            "paragraphs": PARAGRAPHS_ENABLED,
            "polish_model": POLISH_MODEL if POLISH_ENABLED else None,
            "language": LANGUAGE_DEFAULT,
            "cpu_count": os.cpu_count()}


# ---------- постобработка (вторая модель) ----------

_llm = None
_llm_lock = threading.Lock()

POLISH_SYSTEM_PROMPT = (
    "Ты - корректор расшифровок устной речи. Тебе присылают сырой текст, "
    "полученный автоматическим распознаванием речи. Исправь в нём искажения "
    "распознавания: перепутанные, искажённые и слепленные слова, пунктуацию "
    "и заглавные буквы в начале предложений. Исправляй только явно искажённые "
    "слова; оговорки, повторы и слова-заполнители не трогай. Не пересказывай "
    "текст, не добавляй своих слов и мыслей, не меняй порядок и стиль "
    "изложения, не отвечай на вопросы, встречающиеся в тексте, не комментируй. "
    "В ответе верни только исправленный текст, без пояснений."
)

# Маркеры смены темы: с такого слова начинается новый абзац.
_PARA_BREAK = re.compile(
    r"^\s*(во[-\s]+первых|во[-\s]+вторых|в[-\s]+третьих|итак|теперь|"
    r"что\s+касается|кстати|слушайте|переходим|далее|подытожим|итого|"
    r"скажем|например|обратите\s+внимание)\b", re.IGNORECASE)

# Нумерованные заголовки внутри речи: «История вторая», «Пункт третий», 
# «Тема четвёртая». Такой заголовок почти всегда означает начало новой 
# мысли, поэтому он всегда начинает новый абзац. Шаблон ловит 
# «существительное + порядковое прилагательное» в начале предложения.
_PARA_ENUM = re.compile(
    r"^\s*(истор|тем|пункт|факт|блок|эпизод|част|раздел|шаг|случа|пример|"
    r"вопрос|номер|этап|уровн|глав|тезис)\w*\s+"
    r"(перв|втор|трет|четв[ёе]рт|пят|шест|седьм|восьм|девят|десят|"
    r"одиннадцат|двенадцат|тринадцат)\w+", re.IGNORECASE)


# Для split нужен шаблон с захватывающей группой: re.split иначе выбрасывает
# сами разделители (точки!) вместе с пробелами.
_SENT_SPLIT = re.compile(r"([.!?…]+(?:[\"'»)]+)?)\s+")


def _split_sentences(text: str) -> list:
    """Режет текст на предложения, НЕ теряя конечную пунктуацию."""
    parts = _SENT_SPLIT.split(text.strip())
    sentences, buf = [], ""
    for i in range(0, len(parts), 2):
        buf = parts[i] + (parts[i + 1] if i + 1 < len(parts) else "")
        if buf.strip():
            sentences.append(buf.strip())
    return sentences


def _heuristic_paragraphs(text: str, max_chars: int = 800,
                          max_sentences: int = 6) -> str:
    """Разбивает текст на абзацы без LLM.

    Предложения группируются в абзацы по смыслу: новый абзац начинается
    с маркеров смены темы («Во-первых», «Итак», «Что касается"...), 
    нумерованных заголовков («История вторая», «Пункт третий"...) или 
    когда текущий разрастается больше max_sentences предложений /
    max_chars знаков. Работает детерминированно и мгновенно.
    """
    sentences = _split_sentences(text)
    if not sentences:
        return text
    paras, cur, cur_chars = [], [], 0
    for s in sentences:
        if cur and (_PARA_BREAK.match(s) or _PARA_ENUM.match(s)
                    or len(cur) >= max_sentences
                    or cur_chars + len(s) + 1 > max_chars):
            paras.append(" ".join(cur))
            cur, cur_chars = [], 0
        cur.append(s)
        cur_chars += len(s) + 1
    if cur:
        paras.append(" ".join(cur))
    return "\n\n".join(paras)


def _resolve_gguf() -> Path:
    """Путь к файлу GGUF постобработчика: локальный путь или скачивание из HF.

    Если WHISPER_POLISH_MODEL - путь к .gguf, берём его как есть; иначе
    считаем его идентификатором репозитория Hugging Face и скачиваем в кэш
    (в Docker кэш смонтирован томом /models и переживает пересборку).
    """
    candidate = Path(POLISH_MODEL)
    if candidate.suffix.lower() == ".gguf":
        if candidate.is_file():
            return candidate
        raise HTTPException(status_code=503,
                            detail=f"файл модели постобработки не найден: {POLISH_MODEL}")
    try:
        from huggingface_hub import hf_hub_download
    except ImportError:
        raise HTTPException(status_code=503,
                            detail="не установлен huggingface_hub: pip install huggingface_hub")
    # Скачивание (если нужно) идёт в фоновом потоке с отслеживанием прогресса;
    # здесь мы его просто ждём. Строки прогресса для клиента эндпоинт /polish
    # отдаёт до вызова этой функции.
    state = _ensure_polish_download()
    if state is not None:
        state.finished.wait()
        if state.error is not None:
            log.error("Не удалось скачать модель для вычитки %s: %s",
                      POLISH_MODEL, state.error)
            raise HTTPException(status_code=503,
                                detail=f"не удалось скачать модель вычитки: {state.error}")
    t0 = time.time()
    try:
        # К этому моменту файл гарантированно в кэше (скачан раньше или
        # фоновым потоком выше): local_files_only не даёт уйти в сеть.
        path = hf_hub_download(repo_id=POLISH_MODEL, filename=POLISH_FILE,
                               local_files_only=True)
    except Exception as e:
        log.error("Не удалось загрузить модель для вычитки %s: %s", POLISH_MODEL, e)
        raise
    log.info("Модель для вычитки %s загружена (%.1f с)",
             POLISH_FILE, time.time() - t0)
    return Path(path)


def _get_llm():
    """Ленивая загрузка LLM постобработки: один раз, под блокировкой."""
    global _llm
    if _llm is None:
        with _llm_lock:
            if _llm is None:
                try:
                    from llama_cpp import Llama
                except ImportError:
                    raise HTTPException(
                        status_code=503,
                        detail="не установлен llama-cpp-python: "
                               "pip install llama-cpp-python")
                path = _resolve_gguf()
                _llm = Llama(model_path=str(path), n_ctx=8192,
                             n_threads=POLISH_THREADS, verbose=False)
    return _llm


_SENT_END = re.compile(r"[.!?…](?:[\"'»)]+)?\s+")


def _split_chunks(text: str, max_words: int) -> list:
    """Режет текст на куски максимум по max_words слов.

    Граница куска - всегда конец предложения (если он есть в пределах
    последней трети окна); если предложений нет или они очень длинные -
    по последнему пробелу. Куски передаются модели по одному, а склеенный
    результат потом целиком уходит в эвристику абзацев, поэтому граница
    куска не ломает абзацы.
    """
    text = text.strip()
    if not text:
        return []
    words = text.split()
    if len(words) <= max_words:
        return [text]
    chunks = []
    while len(words) > max_words:
        # цель - отпустить max_words слов, но оборвать по последнему
        # концу предложения в пределах окна
        window_words = words[:max_words]
        window = " ".join(window_words)
        cut = 0
        for m in _SENT_END.finditer(window):
            cut = m.end()
        if cut:
            chunk = window[:cut].strip()
            n = len(chunk.split())
            words = words[n:]
        else:
            # предложений нет - режем по словам
            chunks.append(" ".join(window_words))
            words = words[max_words:]
            continue
        chunks.append(chunk)
    if words:
        chunks.append(" ".join(words))
    return chunks


@app.post(BASE_PATH + "/polish")
async def polish(request: Request):
    """Постобработка текста: вычитка ошибок небольшой LLM + абзацы эвристикой.

    Тело запроса: JSON {"text": "...", "llm": bool?, "paragraphs": bool?}.
    Поля llm/paragraphs переопределяют серверные настройки по умолчанию
    (WHISPER_POLISH / WHISPER_PARAGRAPHS). Ответ - NDJSON-поток в том же
    духе, что и /stream: строка info с числом фрагментов, затем фрагменты
    по мере готовности, затем done.
    """
    try:
        body = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="ожидался JSON с полем text")
    text = body.get("text", "").strip() if isinstance(body, dict) else ""
    if not text:
        raise HTTPException(status_code=400, detail="пустой текст")
    use_llm = POLISH_ENABLED if not isinstance(body, dict) or body.get("llm") is None \
        else bool(body.get("llm"))
    use_par = PARAGRAPHS_ENABLED if not isinstance(body, dict) or body.get("paragraphs") is None \
        else bool(body.get("paragraphs"))
    if not use_llm and not use_par:
        raise HTTPException(status_code=404, detail="постобработка отключена "
                            "(WHISPER_POLISH=false и WHISPER_PARAGRAPHS=false)")

    def generate():
        try:
            chunks = _split_chunks(text, POLISH_CHUNK_WORDS) if use_llm else [text]
            # Строку info отдаём СНАЧАЛА - до загрузки LLM: при первом запуске
            # модель постобработки (~2.5 ГБ) скачивается с HF, и если бы сервер
            # молчал всё это время, браузер мог бы оборвать соединение. Заодно
            # клиент сразу видит, сколько фрагментов его ждёт.
            yield _ndjson({"type": "info", "chunks": len(chunks),
                          "llm": use_llm, "paragraphs": use_par})
            if use_llm:
                # При первом запуске модель вычитки (~2.5 ГБ) скачивается: пока
                # она качается, отдаём ход загрузки - эти строки заодно
                # heartbeat для реверс-прокси, соединение не простаивает.
                state = _ensure_polish_download()
                if state is not None:
                    for line in _download_lines(state, "polish", POLISH_FILE):
                        yield line
            llm = _get_llm() if use_llm else None
            pieces = []
            for i, chunk in enumerate(chunks):
                if use_llm:
                    resp = llm.create_chat_completion(
                        messages=[{"role": "system", "content": POLISH_SYSTEM_PROMPT},
                                  {"role": "user", "content": chunk}],
                        temperature=0.2, max_tokens=4096)
                    piece = resp["choices"][0]["message"]["content"].strip()
                else:
                    piece = chunk.strip()
                pieces.append(piece)
                yield _ndjson({"type": "chunk", "index": i, "text": piece})
            # Эвристику абзацев применяем ОДИН РАЗ к склеенному тексту:
            # тогда границы абзацев считаются глобально и абзац может
            # свободно течь через любую границу кусков, а не обрываться на ней.
            if use_par:
                final = _heuristic_paragraphs(" ".join(pieces))
                yield _ndjson({"type": "final", "text": final})
            yield _ndjson({"type": "done"})
        except Exception as exc:
            yield _ndjson({"type": "error", "detail": f"{exc.__class__.__name__}: {exc}"})

    return StreamingResponse(generate(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-cache"})


@app.post(BASE_PATH + "/transcribe")
async def transcribe(file: UploadFile = File(...), language: Optional[str] = None,
                     vad: bool = VAD_DEFAULT, min_silence_ms: int = MIN_SILENCE_MS_DEFAULT,
                     cond_prev: bool = COND_PREV_DEFAULT,
                     batch_size: Optional[str] = None,
                     words: bool = SHORT_LINES_DEFAULT):
    """Простой эндпоинт: multipart-заголовок с файлом, язык можно не указывать."""
    bs = _resolve_batch_size(batch_size)
    return await _transcribe(file, language, bs, words, **_model_params(vad, min_silence_ms, cond_prev, words))


@app.post(BASE_PATH + "/v1/audio/transcriptions")
async def transcribe_openai(file: UploadFile = File(...), language: Optional[str] = None,
                            batch_size: Optional[str] = None,
                            words: bool = SHORT_LINES_DEFAULT):
    """OpenAI-совместимый эндпоинт - к нему можно подключить любой клиент,
    который умеет работать с OpenAI API для транскрибации."""
    bs = _resolve_batch_size(batch_size)
    return await _transcribe(file, language, bs, words)


def _ndjson(obj: dict) -> str:
    return json.dumps(obj, ensure_ascii=False) + "\n"


@app.get(BASE_PATH + "/")
def index():
    """Веб-интерфейс: перетаскивание файлов и стриминг расшифровки.

    Страница отдаётся с подстановкой BASE_PATH: плейсхолдер
    __BASE_PATH__ в static/index.html заменяется на префикс, поэтому все
    запросы интерфейса (stream, polish, config, health) уходят по правильным
    путям независимо от того, задан ли суффикс.
    """
    # no-cache, чтобы браузер всегда получал свежий интерфейс после обновления
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    return HTMLResponse(html.replace("__BASE_PATH__", BASE_PATH),
                        headers={"Cache-Control": "no-cache"})


if BASE_PATH:
    @app.get(BASE_PATH, include_in_schema=False)
    def index_no_slash():
        # /whisper -> /whisper/ (slash needed for relative paths in UI)
        return RedirectResponse(BASE_PATH + "/", status_code=307)


@app.post(BASE_PATH + "/stream")
async def stream(file: UploadFile = File(...), language: Optional[str] = None,
                 vad: bool = VAD_DEFAULT, min_silence_ms: int = MIN_SILENCE_MS_DEFAULT,
                 cond_prev: bool = COND_PREV_DEFAULT,
                 batch_size: Optional[str] = None,
                 words: bool = SHORT_LINES_DEFAULT):
    """Стриминг расшифровки в NDJSON: строка info, затем сегменты по мере
    готовности, затем done. Формат позволяет показывать прогресс в браузере.

    Если модель ещё не загружена (скачивается при первом запуске), поток
    сначала отдаёт строки download с ходом загрузки - соединение остаётся
    живым, а пользователь видит прогресс вместо ошибки или таймаута.
    """
    language = _resolve_language(language)
    path = await _save_upload(file)
    bs = _resolve_batch_size(batch_size)
    model_kwargs = _model_params(vad, min_silence_ms, cond_prev, words)

    def generate():
        try:
            # Ждём загрузки модели, отдавая ход скачивания (это же -
            # heartbeat для реверс-прокси).
            for line in _model_wait_lines():
                yield line
            if bs > 1:
                segments, info = pipeline.transcribe(path, language=language,
                                                    batch_size=bs, **model_kwargs)
            else:
                segments, info = model.transcribe(path, language=language, **model_kwargs)
            yield _ndjson({"type": "info", "duration": info.duration,
                           "language": info.language,
                           "language_probability": info.language_probability,
                           "model": MODEL_SIZE})
            for seg in segments:
                entry = {"type": "segment", "start": seg.start, "end": seg.end,
                         "text": seg.text}
                if words:
                    entry["words"] = _word_list(seg)
                yield _ndjson(entry)
            yield _ndjson({"type": "done"})
        except Exception as exc:
            yield _ndjson({"type": "error",
                           "detail": f"{exc.__class__.__name__}: {exc}"})
        finally:
            _cleanup(path)

    return StreamingResponse(generate(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-cache"})
