# Fine-Tune Qwen2-VL with LoRA

Обучение Vision-Language модели [Qwen2-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct) с адаптерами LoRA.
## Основные возможности
- 💾 **Локальный кеш** датасета ChartQA (`data/hf_cache`) — данные скачиваются один раз.
- ⚙️ **Гибкая конфигурация** через модуль `src.config`.
- 🧠 **Обучение с LoRA** и 4-битной квантизацией для экономии GPU памяти.
- 🔍 **Скрипты обучения и инференса** с минимальным количеством кода в `train.py` и `inference.py`.

## Структура проекта
```
fine-tune-vlm/
├── src/
│   ├── __init__.py
│   ├── config.py        # Пути, гиперпараметры, LoRA/quant настройки
│   ├── data.py          # Загрузка и подготовка датасета
│   ├── models.py        # Инициализация модели и генерация текста
│   └── training.py      # Обёртки над TRL SFTTrainer
├── train.py             # Точка входа для обучения
├── inference.py         # Простой скрипт инференса
├── requirements.txt
└── README.md
```

## Установка
1. Установите зависимости:
   ```bash
   pip install -r requirements.txt
   ```
2. (Опционально) если вы скачали модель локально:
   ```bash
   git clone https://huggingface.co/Qwen/Qwen2-VL-7B-Instruct ./models/Qwen2-VL-7B-Instruct
   export QWEN_MODEL_PATH=$PWD/models/Qwen2-VL-7B-Instruct
   ```
   Без переменной окружения веса подтянутся с Hugging Face.

## Использование
### Обучение
```bash
python train.py
```
Скрипт:
- скачивает/кеширует ChartQA в `data/hf_cache`;
- подготавливает данные к формату Qwen2-VL;
- загружает базовую модель (локально или из HF), добавляет LoRA;
- запускает SFTTrainer и сохраняет адаптеры в `output/`.

### Инференс
```bash
python inference.py
```
По умолчанию выводит ответ на первый пример из тестового сета. Можно изменить индекс, передав аргумент в `main(sample_index=...)` (либо отредактировать скрипт).

## Настройка
Все ключевые параметры собраны в `src/config.py`:
- пути (`PROJECT_ROOT`, `DATA_CACHE_DIR`, `OUTPUT_DIR`);
- идентификатор или путь до модели (`MODEL_SOURCE`);
- гиперпараметры обучения и LoRA;
- поведение квантизации (`BITSANDBYTES_CONFIG`).

`DATA_CACHE_DIR` автоматически создаётся внутри проекта, поэтому датасет загружается один раз и может обновляться/очищаться вручную.

## Требования
- Python 3.9+
- GPU ≥16GB (4-bit quantization помогает вписаться в память)
- Доступ к CUDA / ROCm (или CPU для тестовых запусков без обучения)

## Полезные заметки
- Если нужно отключить квантизацию — передайте `use_quantization=False` в `load_model_and_processor`.
- Для возобновления обучения используйте содержимое `output/`.
- При работе в офлайн-среде скачайте и веса, и датасет заранее (через `huggingface-cli` или `git clone`).
