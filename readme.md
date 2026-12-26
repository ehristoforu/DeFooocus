# DeFooocus Remastered

Возрождение Fooocus: простая, комфортная, «однокнопочная» all-in-one программа для генерации изображений, видео, аудио и 3D. Движок — git submodule `vendor/ComfyUI`.

## Идеология

- Один клик до результата: пресеты и разумные умолчания уже настроены.
- Простое всегда первым: графы, ноды и технические параметры скрыты в Advanced/Workflows.
- Все модели движка в одном интерфейсе: архитектура определяется автоматически.
- Приватность и офлайн, бесплатно и открыто (GPL-3.0).
- Поддержка NVIDIA, AMD, Intel, Apple и CPU/iGPU; профили для малой VRAM и RAM.

## Текущее состояние

Этап 1: фундамент движка.

- `vendor/ComfyUI` — git submodule движка на коммите `42fcf290e59d10fc02f0ffeda9a2be8232402b88` (v0.50.0).
- `hardware.py` — детект железа и выбор профиля памяти; флаги движка.
- `engine/` — процесс движка, HTTP/WebSocket клиент, события и blueprints.
- `paths.py`, `cli.py`, `version.py` — конфигурация путей и CLI.

```bash
python cli.py doctor
python cli.py engine-args --profile low-vram
python -m pytest tests/unit -q
```

## Структура

- `assets/`, `language/`, `online/`, `presets/`, `sdxl_styles/`, `wildcards/` — данные и локализация.
- `models/` — папки моделей, подключаемые к движку через `extra_model_paths.yaml`.
- `examples/` — локальная справочная коллекция, в git не входит.
- `tests/` — unit-тесты.
