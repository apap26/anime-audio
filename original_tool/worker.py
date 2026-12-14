"""Invoked in model-specific virtualenvs, never in the GUI interpreter."""
import argparse
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path

from .events import emit
from .pipeline import BANDIT_CHECKPOINT, MDX_MODELS, TRACKS, save_json


def mdx(original, out):
    from .mdx_engine import separate_audio
    separate_audio(original, out, MDX_MODELS, work=out/'.work/mdx',
                   output_names=dict(Vocals=TRACKS['voice'], Instrumental=TRACKS['background']),
                   include_original=False, manifest_name='mdx_manifest.json',
                   progress=lambda fraction, message: emit('mdx', fraction, message))


def bandit(original, out):
    import numpy as np
    import soundfile as sf
    import torch
    from stereo_bandit import joint_chunked_inference, load_stereo
    from finetune_bandit_pilot import cool_down
    torch.set_num_threads(4)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA недоступна для BandIt')
    emit('bandit', 0., 'Загрузка stereo BandIt: речь, музыка и SFX')
    model = load_stereo(BANDIT_CHECKPOINT).eval().cuda()
    info = sf.info(original)
    names = dict(sfx=TRACKS['sfx'], speech=TRACKS['bandit_speech'], music=TRACKS['bandit_music'])
    targets = {stem: out/name for stem, name in names.items()}
    partials = {stem: path.with_name(path.stem+'.partial.wav') for stem, path in targets.items()}
    if any(path.exists() for path in targets.values()) or info.samplerate != 48000 or info.channels != 2:
        raise ValueError('Invalid BandIt input or existing output')
    peaks = {stem: 0. for stem in names}
    with ExitStack() as stack:
        source = stack.enter_context(sf.SoundFile(original))
        writers = {stem: stack.enter_context(sf.SoundFile(path, mode='w', samplerate=48000,
                                                         channels=2, subtype='FLOAT'))
                   for stem, path in partials.items()}
        for start in range(0, info.frames, 60*48000):
            cool_down()
            end = min(start+60*48000, info.frames)
            begin, stop = max(0, start-2*48000), min(info.frames, end+2*48000)
            source.seek(begin)
            audio = source.read(stop-begin, dtype='float32', always_2d=True)
            results = joint_chunked_inference(model, torch.from_numpy(audio.T.copy()), device='cuda')
            for stem in names:
                selected = results[stem].numpy().T[start-begin:end-begin]
                if selected.shape != (end-start, 2) or not np.isfinite(selected).all():
                    raise ValueError(f'Invalid BandIt {stem} output')
                writers[stem].write(selected)
                peaks[stem] = max(peaks[stem], float(np.abs(selected).max()))
            emit('bandit', end/info.frames, f'BandIt: {end/48000:.1f} / {info.duration:.1f} с')
    for stem, path in partials.items():
        path.replace(targets[stem])
    save_json(out/'bandit_manifest.json', dict(checkpoint=str(BANDIT_CHECKPOINT),
              checkpoint_sha256=hashlib.sha256(BANDIT_CHECKPOINT.read_bytes()).hexdigest(),
              in_channels=2, precision='CUDA FP32', outer_block_seconds=60, context_seconds=2,
              inner_chunk_seconds=12, overlap_seconds=2, heads=['speech', 'music', 'sfx'], files=names,
              frames=info.frames, sample_rate=48000, channels=2, subtype='FLOAT', peaks=peaks, complete=True))


def verify(original, out, files):
    import numpy as np
    import soundfile as sf
    info = sf.info(original)
    report = dict(frames=info.frames, seconds=info.duration, sample_rate=48000, channels=2,
                  files={}, note='Integrity/length checks, not a separation quality score.')
    for index, name in enumerate(files):
        path = out/name
        metadata = sf.info(path)
        if (metadata.frames, metadata.samplerate, metadata.channels, metadata.subtype) != (info.frames, 48000, 2, 'FLOAT'):
            raise ValueError(f'Неверная длина/формат: {name}')
        peak, energy = 0., 0.
        for block in sf.blocks(path, blocksize=480000, dtype='float32', always_2d=True):
            if not np.isfinite(block).all():
                raise ValueError(f'NaN/Inf в файле {name}')
            peak = max(peak, float(np.abs(block).max()))
            energy += float(np.square(block.astype(np.float64)).sum())
        report['files'][name] = dict(peak=peak, rms=(energy/(info.frames*2))**.5)
        emit('verify', (index+1)/len(files), 'Проверен '+name)
    report['complete'] = True
    save_json(out/'verification.json', report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['mdx', 'bandit', 'verify'])
    parser.add_argument('--original', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--files', nargs='+', default=[])
    args = parser.parse_args()
    if args.stage == 'verify':
        verify(args.original, args.out, args.files)
    else:
        globals()[args.stage](args.original, args.out)
