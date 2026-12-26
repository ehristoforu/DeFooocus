# DeFooocus Remastered

Возрождение Fooocus: простая, комфортная, «однокнопочная» all-in-one программа для генерации изображений, видео, аудио и 3D. Движок — оригинальный ComfyUI, закреплённый git submodule.

## Идеология

- Один клик до результата: пресеты и разумные умолчания уже настроены.
- Простое всегда первым: графы, ноды и технические параметры скрыты в Advanced/Workflows.
- Все модели ComfyUI в одном интерфейсе: архитектура определяется автоматически.
- Приватность и офлайн, бесплатно и открыто (GPL-3.0).
- Поддержка NVIDIA, AMD, Intel, Apple и CPU/iGPU; профили для малой VRAM и RAM.

## Текущее состояние

Этап 1: фундамент движка.

- `vendor/ComfyUI` — submodule на коммите `42fcf290e59d10fc02f0ffeda9a2be8232402b88` (v0.50.0).
- `hardware.py` — детект железа и выбор профиля памяти; флаги для `vendor/ComfyUI/comfy/cli_args.py`.
- `engine/comfy/` — процесс ComfyUI, HTTP/WebSocket клиент и события.
- `paths.py`, `cli.py`, `version.py` — конфигурация путей и CLI.

```bash
python cli.py doctor
python cli.py engine-args --profile low-vram
python -m pytest tests/unit -q
```

## Структура

- `assets/`, `language/`, `online/`, `presets/`, `sdxl_styles/`, `wildcards/` — данные и локализация.
- `models/` — папки моделей, подключаемые к ComfyUI через `extra_model_paths.yaml`.
- `vendor/ComfyUI` — движок, pinned submodule.
- `examples/` — локальная справочная коллекция, в git не входит.
- `tests/` — unit-тесты.
