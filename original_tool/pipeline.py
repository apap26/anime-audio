"""Standard-library orchestration; neural runtimes live in separate processes."""
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import fcntl
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import time

from .events import emit, parse

ROOT = Path(__file__).resolve().parent.parent
MDX_PYTHON = ROOT/'uvr-env/bin/python'
BANDIT_PYTHON = ROOT/'bandit-v2-Wolfram/.venv/bin/python'
MDX_MODELS = ROOT/'uvr-models'
BANDIT_CHECKPOINT = ROOT/'experiments/bandit_stereo_01/best.ckpt'
TRACKS = dict(original='00_original.wav', voice='01_mdx_voice.wav',
              background='02_mdx_background.wav', sfx='03_bandit_sfx.wav',
              bandit_speech='04_bandit_speech.wav', bandit_music='05_bandit_music.wav')


class Cancelled(Exception):
    pass


@dataclass
class Job:
    source: Path
    output: Path
    audio_track: int = 0
    mdx: bool = True
    bandit: bool = True
    start: float = 0.
    duration: float | None = None

    def validate(self):
        self.source = Path(self.source).expanduser().resolve()
        self.output = Path(self.output).expanduser().resolve()
        if not self.source.is_file():
            raise ValueError('Исходный файл не найден')
        if not self.mdx and not self.bandit:
            raise ValueError('Выберите MDX и/или BandIt')
        if self.audio_track < 0 or not math.isfinite(self.start) or self.start < 0:
            raise ValueError('Некорректный номер дорожки или начало фрагмента')
        if self.duration is not None and (not math.isfinite(self.duration) or self.duration <= 0):
            raise ValueError('Длительность фрагмента должна быть больше нуля')
        if self.output.exists() and (not self.output.is_dir() or any(self.output.iterdir())):
            raise ValueError('Папка результата уже занята — выберите новую пустую папку')


def save_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
    temporary.replace(path)


def probe_media(source):
    result = subprocess.run(['ffprobe', '-v', 'error', '-show_streams', '-show_format',
                             '-of', 'json', str(source)], capture_output=True, text=True, timeout=30)
    if result.returncode:
        raise ValueError('ffprobe не смог открыть файл: '+result.stderr.strip())
    data = json.loads(result.stdout)
    tracks = []
    for stream in data.get('streams', []):
        if stream.get('codec_type') != 'audio':
            continue
        tags = stream.get('tags', {})
        tracks.append(dict(ordinal=len(tracks), index=stream['index'],
                           codec=stream.get('codec_name'), channels=stream.get('channels'),
                           sample_rate=stream.get('sample_rate'), language=tags.get('language', 'und'),
                           title=tags.get('title') or tags.get('handler_name', ''),
                           duration=stream.get('duration')))
    if not tracks:
        raise ValueError('В файле нет аудиодорожек')
    return dict(source=str(Path(source).resolve()), tracks=tracks,
                duration=float(data.get('format', {}).get('duration') or 0))


def preflight(job):
    required = []
    if job.mdx:
        required += [MDX_PYTHON]+[MDX_MODELS/name for name in (
            'UVR-MDX-NET-Inst_HQ_3.onnx', 'download_checks.json',
            'mdx_model_data.json', 'vr_model_data.json')]
    if job.bandit:
        required += [BANDIT_PYTHON, BANDIT_CHECKPOINT]
    # The verifier uses the existing soundfile/numpy runtime regardless of selected models.
    required += [BANDIT_PYTHON]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise ValueError('Не найдены компоненты инструмента:\n'+'\n'.join(missing))


def unique_output(parent, stem, occupied=()):
    base = Path(parent)/(stem+'_original')
    path = base
    index = 2
    used = {Path(p).resolve() for p in occupied}
    while path.exists() or path.resolve() in used:
        path = base.with_name(base.name+f'_{index:02d}')
        index += 1
    return path


class Runner:
    def __init__(self, job):
        self.job = job
        self.active = None
        self.log = None
        self.report = None

    def stop_child(self):
        child = self.active
        if child is None:
            return
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            child.wait(timeout=5)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
        self.active = None

    def command(self, args, stage, low, high, duration=None):
        environment = dict(os.environ, OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                           PYTHONUNBUFFERED='1', PYTHONPATH=str(ROOT))
        self.active = subprocess.Popen([str(a) for a in args], cwd=ROOT, env=environment,
                                       stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, errors='replace',
                                       bufsize=1, start_new_session=True)
        child = self.active
        try:
            for line in child.stdout:
                if self.log:
                    self.log.write(line)
                    self.log.flush()
                event = parse(line.strip())
                if event is not None:
                    fraction = event.get('fraction')
                    emit(stage, None if fraction is None else low+(high-low)*max(0., min(1., fraction)),
                         event.get('message', ''))
                elif duration and line.startswith('out_time_us='):
                    try:
                        fraction = float(line.split('=', 1)[1])/1_000_000/duration
                        emit(stage, low+(high-low)*max(0., min(1., fraction)), 'Извлечение звука')
                    except ValueError:
                        pass
                elif line.strip():
                    print(line.rstrip(), flush=True)
            result = child.wait()
            if result:
                raise RuntimeError(f'Этап «{stage}» завершился с кодом {result}; подробности в processing.log')
        finally:
            self.stop_child()
            child.stdout.close()
        emit(stage, high)

    def decode(self, media):
        job = self.job
        target = job.output/TRACKS['original']
        partial = job.output/'00_original.partial.wav'
        command = ['ffmpeg', '-nostdin', '-hide_banner', '-loglevel', 'error', '-n']
        if job.start:
            command += ['-ss', str(job.start)]
        command += ['-i', str(job.source), '-map', f'0:a:{job.audio_track}', '-vn', '-sn', '-dn']
        if job.duration is not None:
            command += ['-t', str(job.duration)]
        command += ['-ac', '2', '-ar', '48000', '-c:a', 'pcm_f32le',
                    '-progress', 'pipe:1', '-nostats', str(partial)]
        total = max(0., media['duration']-job.start)
        if job.duration is not None:
            total = min(total, job.duration) if total else job.duration
        self.command(command, 'decode', 0., .06, duration=total or None)
        metadata = probe_media(partial)
        if not metadata['duration']:
            raise ValueError('После извлечения получилась пустая дорожка')
        partial.replace(target)
        return target

    def run(self):
        job = self.job
        job.validate()
        preflight(job)
        media = probe_media(job.source)
        if job.audio_track >= len(media['tracks']):
            raise ValueError('Выбранной аудиодорожки в файле нет')
        if media['duration'] and job.start >= media['duration']:
            raise ValueError('Начало фрагмента находится за концом файла')
        with (ROOT/'.original_tool_gpu.lock').open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError('Другое окно «Разбор оригинала» уже выполняет обработку') from None
            job.output.mkdir(parents=True, exist_ok=True)
            manifest = job.output/'project.json'
            config = {key:str(value) if isinstance(value, Path) else value for key,value in asdict(job).items()}
            self.report = dict(version=1, status='running', created_utc=datetime.now(timezone.utc).isoformat(),
                               settings=config, selected_track=media['tracks'][job.audio_track],
                               sample_rate=48000, channels=2, subtype='FLOAT',
                               normalization=False, tracks={}, complete=False)
            save_json(manifest, self.report)
            started = time.monotonic()
            with (job.output/'processing.log').open('w', encoding='utf-8') as self.log:
                try:
                    emit('decode', 0., 'Извлечение выбранной аудиодорожки')
                    original = self.decode(media)
                    self.report['tracks']['original'] = TRACKS['original']
                    save_json(manifest, self.report)
                    if job.mdx:
                        upper = .70 if job.bandit else .92
                        emit('mdx', .06, 'MDX: голос и фон, CUDA FP32')
                        self.command([MDX_PYTHON, '-m', 'original_tool.worker', 'mdx',
                                      '--original', original, '--out', job.output], 'mdx', .06, upper)
                        self.report['tracks'].update(voice=TRACKS['voice'], background=TRACKS['background'])
                        save_json(manifest, self.report)
                    if job.bandit:
                        low = .70 if job.mdx else .06
                        emit('bandit', low, 'BandIt: речь, музыка и SFX, stereo CUDA FP32')
                        self.command([BANDIT_PYTHON, '-m', 'original_tool.worker', 'bandit',
                                      '--original', original, '--out', job.output], 'bandit', low, .92)
                        self.report['tracks'].update({name: TRACKS[name]
                            for name in ('sfx', 'bandit_speech', 'bandit_music')})
                        save_json(manifest, self.report)
                    emit('verify', .92, 'Проверка формата, длины и целостности WAV')
                    self.command([BANDIT_PYTHON, '-m', 'original_tool.worker', 'verify',
                                  '--original', original, '--out', job.output,
                                  '--files', *self.report['tracks'].values()], 'verify', .92, 1.)
                    verification = json.loads((job.output/'verification.json').read_text())
                    self.report.update(status='complete', complete=True,
                                       frames=verification['frames'], duration_seconds=verification['seconds'],
                                       elapsed_seconds=time.monotonic()-started)
                    (job.output/'README.txt').write_text(self.instructions(), encoding='utf-8')
                    # Only job-owned temporary audio; retain logs and all final WAV.
                    import shutil
                    shutil.rmtree(job.output/'.work', ignore_errors=True)
                    save_json(manifest, self.report)
                    emit('complete', 1., 'Готово — WAV можно загружать в Kdenlive / Cubase', output=str(job.output))
                except BaseException as error:
                    self.stop_child()
                    cancelled = isinstance(error, (Cancelled, KeyboardInterrupt))
                    self.report.update(status='cancelled' if cancelled else 'failed',
                                       error=str(error), elapsed_seconds=time.monotonic()-started)
                    save_json(manifest, self.report)
                    raise
                finally:
                    self.log = None

    def instructions(self):
        tracks = '\n'.join(f'  {filename}' for filename in self.report['tracks'].values())
        return (f'РАЗБОР ОРИГИНАЛА\n\nИсточник: {self.job.source}\n'
                f'Аудиодорожка: {self.job.audio_track} (нумерация с нуля)\n'
                f'Начало в исходнике: {self.job.start:.3f} s\n\n{tracks}\n\n'
                'Все WAV: stereo, 48 kHz, float32, одинаковая длина. Ставить от одного нуля.\n'
                'Для фрагмента ноль WAV соответствует указанному началу в исходнике.\n'
                '01_mdx_voice — голос/вокал; 02_mdx_background — instrumental, включая сохранившиеся SFX.\n'
                '03_bandit_sfx — источник отдельных ручных вставок эффектов.\n'
                '04_bandit_speech — речь BandIt; 05_bandit_music — музыка BandIt.\n'
                'Используйте альтернативные разделения для ручного восстановления повреждённых мест.\n'
                'Фон уже может содержать тот же эффект: подмешивайте SFX точечно.\n'
                'Автоматическая сумма MDX + BandIt не создаётся. Индивидуальной нормализации нет.\n'
                'Float WAV может хранить пики выше 0 dBFS; для мониторинга уменьшайте общий мастер.\n')
