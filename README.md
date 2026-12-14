# Anime Audio · Разбор оригинала

Локальное приложение для подготовки звука к переозвучке. Выберите дорожку в видео или откройте аудиофайл, чтобы получить синхронные WAV для монтажа в Cubase, Kdenlive или другой программе.

| Этап | Результат | Как использовать |
| --- | --- | --- |
| FFmpeg | Оригинал | Сверять тайминг и звучание |
| MDX-Net | Голос и фон | Взять фон за основу новой озвучки |
| BandIt Stereo | Речь, музыка и эффекты | Вернуть отдельные звуки, которые пропали вместе с голосом |

Все дорожки начинаются в одной точке и имеют одинаковую длину. Формат — **стерео, 48 кГц, WAV float32**. Можно обработать короткий фрагмент или поставить несколько файлов в очередь.

## Быстрый старт без моделей

В Linux установите Python 3.10+ и FFmpeg с `ffprobe`. Для просмотра списка дорожек видеокарта не нужна.

```bash
git clone https://github.com/apap26/anime-audio.git
cd anime-audio
./start_original_tool.sh probe "episode.mkv"
```

Для графического интерфейса:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install PySide6
./start_original_tool.sh gui
```

## Настройка разделения звука

Для обработки нужны NVIDIA GPU, драйвер с поддержкой CUDA и `nvidia-smi`. **Веса и обучающие данные в репозиторий не входят.** Если есть только модель MDX, отключите BandIt в окне или передайте `--no-bandit`.

### Окружение для проверки WAV и BandIt

Интерпретатор `bandit-v2-Wolfram/.venv/bin/python` проверяет готовые WAV даже при работе только с MDX. Ниже приведена конфигурация для Python 3.10 и CUDA 11.8. Команды выполняются из корня проекта.

```bash
git clone https://github.com/wolfram0108/bandit-v2-Wolfram.git
git -C bandit-v2-Wolfram checkout e6bdc5bf56abc10d72f09fb6214c224e0da5864b
git -C bandit-v2-Wolfram apply ../bandit-stereo.patch
python3.10 -m venv bandit-v2-Wolfram/.venv
BP=bandit-v2-Wolfram/.venv/bin/python
$BP -m pip install torch==2.5.1 torchaudio==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu118
$BP -m pip install numpy==1.26.4 soundfile tqdm einops librosa hydra-core pytorch-lightning pandas julius
```

Патч добавляет выбор числа входных каналов в `create_model`. Для разделения через BandIt нужен совместимый **стерео**-чекпойнт `experiments/bandit_stereo_01/best.ckpt`. Исходные моно-веса `bandit-v2-Wolfram/models/checkpoint-multi.ckpt` используются для инициализации при обучении и в тестах, но не заменяют стерео-модель.

### MDX-Net

```bash
python3.10 -m venv uvr-env
UVR=uvr-env/bin/python
$UVR -m pip install --no-deps -r requirements-uvr.txt
$BP -c 'import site; print(site.getsitepackages()[0])' > "$( $UVR -c 'import site; print(site.getsitepackages()[0])' )/bandit.pth"
```

В каталог `uvr-models/` поместите модель `UVR-MDX-NET-Inst_HQ_3.onnx` и файлы метаданных `download_checks.json`, `mdx_model_data.json`, `vr_model_data.json` из кэша [audio-separator](https://github.com/nomadkaraoke/python-audio-separator).

### Проба на 30 секундах

```bash
./start_original_tool.sh run "episode.mkv" --audio-track 0 \
  --start 300 --duration 30 --no-bandit --out ./preview
```

Прослушайте `preview/02_mdx_background.wav` рядом с оригиналом. Проверка WAV выявляет ошибки формата и длины, но остатки речи нужно оценивать на слух.

**[Руководство: очередь, параметры CLI, файлы результата и тесты →](original_tool/README.md)**
