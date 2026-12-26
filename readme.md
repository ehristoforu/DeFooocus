# DeFooocus Remastered

Возрождение Fooocus: простая, комфортная, «однокнопочная» all-in-one программа для генерации изображений, видео, аудио и 3D. Движок — git submodule `vendor/ComfyUI`.

## Идеология

- Один клик до результата: пресеты и разумные умолчания уже настроены.
- Простое всегда первым: графы, ноды и технические параметры скрыты в Advanced/Workflows.
- Все модели движка в одном интерфейсе: архитектура определяется автоматически.
- Приватность и офлайн, бесплатно и открыто (GPL-3.0).
- Поддержка NVIDIA, AMD, Intel, Apple и CPU/iGPU; профили для малой VRAM и RAM.

## Текущее состояние

- `vendor/ComfyUI` — git submodule движка на коммите `42fcf290e59d10fc02f0ffeda9a2be8232402b88` (v0.50.0).
- `hardware.py` — детект железа и выбор профиля памяти.
- `engine/` — процесс движка, HTTP/WebSocket клиент, события, компилятор blueprints, каталог и generic-графы.
- `domain/` — запросы, пресеты, стили, wildcards, метаданные.
- `services/` — очередь задач и сервис генерации.
- `ui/app.py` — Gradio 5 интерфейс с генерацией, стилями, пресетами и галереей.

```bash
python cli.py doctor
python cli.py templates --media video
python cli.py engine-args --profile low-vram
python cli.py engine-check
python cli.py generate --prompt "a cat" --model model.safetensors
python cli.py run
python -m pytest tests/unit -q
```

## Структура

- `assets/`, `language/`, `online/`, `presets/`, `sdxl_styles/`, `wildcards/` — данные и локализация.
- `models/` — папки моделей, подключаемые к движку через `extra_model_paths.yaml`.
- `examples/` — локальная справочная коллекция, в git не входит.
- `tests/` — unit-тесты.
