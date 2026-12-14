"""The MDX settings auditioned on 0308, reusable by the GUI and legacy runner."""
import hashlib
import json
import logging
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import soundfile as sf
import torch
import torchaudio
from audio_separator.separator import Separator
from audio_separator.separator.uvr_lib_v5 import spec_utils


def cool_down(notify=None):
    for _ in range(60):
        result = subprocess.run(['nvidia-smi', '--query-gpu=temperature.gpu', '--format=csv,noheader,nounits'],
                                capture_output=True, text=True, check=True, timeout=10)
        temperature = float(result.stdout.strip().splitlines()[0])
        if temperature < 78:
            return
        message = f'GPU {temperature}°C — пауза на охлаждение'
        print(message, flush=True)
        if notify:
            notify(None, message)
        time.sleep(10)
    raise RuntimeError('GPU не остыла за 10 минут')


def separate_audio(original, out, model_dir, *, work=None, output_names=None,
                   include_original=True, manifest_name='manifest.json', progress=None):
    torch.set_num_threads(4)
    original, out, model_dir = map(Path, (original, out, model_dir))
    work = Path(work) if work is not None else out/'.work'
    names = output_names or dict(Vocals='01_vocals.wav', Instrumental='02_instrumental.wav')
    info = sf.info(original)
    if info.samplerate != 48000 or info.channels != 2 or not info.frames:
        raise ValueError('MDX expects nonempty stereo 48 kHz reference')
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA недоступна: MDX настроен на GPU')
    out.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    if any((out/name).exists() for name in names.values()) or (out/manifest_name).exists():
        raise ValueError('MDX output already exists; use a new output directory')
    if progress:
        progress(0., 'Загрузка MDX-Net на CUDA')
    settings = dict(hop_length=1024, segment_size=128, overlap=.5, batch_size=1, enable_denoise=False)
    separator = Separator(model_file_dir=str(model_dir), output_dir=str(work),
                          output_format='WAV', sample_rate=44100, log_level=logging.INFO,
                          normalization_threshold=1., amplification_threshold=0., mdx_params=settings)
    separator.load_model(model_filename='UVR-MDX-NET-Inst_HQ_3.onnx')
    model = separator.model_instance
    if not isinstance(model.model_run, torch.nn.Module) or next(model.model_run.parameters()).device.type != 'cuda':
        raise RuntimeError('Expected converted MDX PyTorch network on CUDA, not CPU ONNX fallback')

    def write_float(stem_path, stem_source):
        data = np.asarray(stem_source, dtype=np.float32)
        if data.ndim != 2 or data.shape[1] != 2 or not np.isfinite(data).all():
            raise ValueError('Invalid UVR stereo output')
        sf.write(work/Path(stem_path).name, data, 44100, subtype='FLOAT')

    model.write_audio = write_float
    old_normalize = spec_utils.normalize
    spec_utils.normalize = lambda wave, **kwargs: wave
    partials = {stem: out/(Path(name).stem+'.partial.wav') for stem, name in names.items()}
    writers = {}
    peaks = {stem: 0. for stem in names}
    frames_written = 0
    try:
        for stem, path in partials.items():
            writers[stem] = sf.SoundFile(path, mode='w', samplerate=48000, channels=2, subtype='FLOAT')
        with sf.SoundFile(original) as source:
            for start in range(0, info.frames, 120*48000):
                cool_down(progress)
                end = min(start+120*48000, info.frames)
                begin, stop = max(0, start-2*48000), min(info.frames, end+2*48000)
                source.seek(begin)
                audio = source.read(stop-begin, dtype='float32', always_2d=True)
                if audio.shape != (stop-begin, 2) or not np.isfinite(audio).all():
                    raise ValueError('Invalid MDX input block')
                # audio-separator rejects all-zero files as invalid. An entirely
                # silent block (including context) has silent stems of equal length.
                silent = not np.any(audio)
                if silent:
                    selected = np.zeros((end-start, 2), dtype=np.float32)
                else:
                    sf.write(work/'input.wav', audio, 48000, subtype='FLOAT')
                    separator.separate(str(work/'input.wav'), {'Vocals': 'vocals', 'Instrumental': 'instrumental'})
                for stem in names:
                    if not silent:
                        audio, rate = sf.read(work/(stem.lower()+'.wav'), dtype='float32', always_2d=True)
                        audio = torchaudio.functional.resample(torch.from_numpy(audio.T.copy()), rate, 48000).numpy().T
                        selected = audio[start-begin:start-begin+end-start]
                    if len(selected) != end-start or not np.isfinite(selected).all():
                        raise ValueError('UVR duration mismatch')
                    writers[stem].write(selected)
                    peaks[stem] = max(peaks[stem], float(np.abs(selected).max()))
                frames_written += end-start
                print(f'UVR exported {frames_written/48000:.3f}/{info.frames/48000:.3f}s', flush=True)
                if progress:
                    progress(frames_written/info.frames, f'MDX: {frames_written/48000:.1f} / {info.duration:.1f} с')
    finally:
        for writer in writers.values():
            writer.close()
        spec_utils.normalize = old_normalize
    if frames_written != info.frames:
        raise ValueError('Incomplete UVR export')
    for stem, path in partials.items():
        path.replace(out/names[stem])
    if include_original:
        shutil.copy2(original, out/'00_original.wav')
    report = dict(model='UVR-MDX-NET-Inst_HQ_3.onnx',
                  model_sha256=hashlib.sha256((model_dir/'UVR-MDX-NET-Inst_HQ_3.onnx').read_bytes()).hexdigest(),
                  engine='audio-separator 0.30.2, onnx2torch CUDA FP32', settings=settings,
                  outer_block_seconds=120, context_seconds=2, model_sample_rate=44100,
                  output_sample_rate=48000, channels=2, frames=info.frames, subtype='FLOAT',
                  normalization=False, amplification=False, peaks=peaks, complete=True,
                  files=names, note='Vocals/instrumental, not speech/music/SFX. SFX can appear in either output. '
                  'Normalization disabled; float writer; standard model compensation retained.')
    (out/manifest_name).write_text(json.dumps(report, indent=2), encoding='utf-8')
    return report
