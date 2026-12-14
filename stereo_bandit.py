#!/usr/bin/env python3
"""Native two-channel BandIt: shared L/R encoder, two complex masks per stem."""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from finetune_bandit_pilot import load_model, cool_down, STEMS
from simple_inference import create_model
from prepare_subtraction import sha256, subtract_audio


def inflate_state(mono_state, stereo_model):
    """Duplicate GLU values AND gates separately; average L/R input projections.

    For dual-mono input this preserves the mono function (up to rounding).
    This is initialization, not a claim that mono weights understand stereo.
    """
    result = {}
    for key, target in stereo_model.state_dict().items():
        source = mono_state[key]
        if source.shape == target.shape:
            result[key] = source.clone()
        elif key.startswith('band_split.'):
            if source.ndim == 1:
                result[key] = source.repeat(2)
            else:
                result[key] = source.repeat(1, 2)/2
        elif key.startswith('mask_estim.'):
            # Linear output is [values, gates], each containing channel/freq/reim.
            values, gates = source.chunk(2, dim=0)
            result[key] = torch.cat([values, values, gates, gates], dim=0)
        else:
            raise ValueError(f'Unexpected incompatible tensor: {key}')
        if result[key].shape != target.shape:
            raise ValueError(f'Inflation shape mismatch: {key}')
    return result


def initialize_stereo(checkpoint):
    mono = load_model(checkpoint)
    stereo = create_model(STEMS, in_channels=2)
    stereo.load_state_dict(inflate_state(mono.state_dict(), stereo), strict=True)
    return stereo


def load_stereo(path):
    saved = torch.load(path, map_location='cpu', weights_only=False)
    if saved.get('in_channels') != 2:
        raise ValueError('Expected a native stereo checkpoint with in_channels=2')
    model = create_model(STEMS, in_channels=2)
    model.load_state_dict(saved['state_dict'], strict=True)
    return model


@torch.inference_mode()
def joint_chunked_inference(model, audio, fs=48000, chunk_seconds=12,
                           overlap_seconds=2, device='cuda'):
    """Shared chunk boundaries and overlap weights, including short final tails."""
    chunk = round(fs*chunk_seconds)
    overlap = round(fs*overlap_seconds)
    if audio.ndim != 2 or audio.shape[0] != 2 or not audio.shape[1]:
        raise ValueError('Expected nonempty (2, samples) stereo audio')
    if not 0 <= overlap < chunk:
        raise ValueError('Require 0 <= overlap < chunk')
    samples = audio.shape[1]
    outputs = {stem: torch.zeros_like(audio, device='cpu') for stem in model.stems}
    weights = torch.zeros(samples)
    for start in range(0, samples, chunk-overlap):
        stop = min(start+chunk, samples)
        actual = stop-start
        batch = torch.nn.functional.pad(audio[:, start:stop], (0, chunk-actual))
        estimates = model({'mixture': {'audio': batch[None].to(device)}})['estimates']
        window = torch.ones(actual)
        if start and overlap:
            n = min(actual, overlap)
            window[:n] *= torch.linspace(0, 1, overlap)[:n]
        if stop < samples and overlap:
            window[-overlap:] *= torch.linspace(1, 0, overlap)
        weights[start:stop] += window
        for stem in outputs:
            prediction = estimates[stem]['audio'][0, :, :actual].float().cpu()
            outputs[stem][:, start:stop] += prediction*window
        if stop == samples:
            break
    if (weights <= 0).any():
        raise ValueError('Uncovered samples in overlap-add')
    return {stem: result/weights for stem, result in outputs.items()}


def separate(args):
    if args.out.exists() and any(args.out.iterdir()):
        raise ValueError('Use a new, empty output directory')
    info = sf.info(args.original)
    if info.samplerate != 48000 or info.channels != 2:
        raise ValueError('Expected stereo 48 kHz reference')
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    model = load_stereo(args.checkpoint).eval().cuda()
    # Bounded RAM and periodic cooling: outer blocks have real context on both sides.
    names = [s+'_estimate.wav' for s in STEMS] + [
        'me_from_stems.wav', 'residual_original_minus_speech.wav']
    writers = {name: sf.SoundFile(args.out/name, mode='w', samplerate=48000,
                                 channels=2, subtype='FLOAT') for name in names}
    statistics = {name: dict(peak=0., sum_squares=0.) for name in names}
    block, context = 60*48000, 2*48000
    try:
        with sf.SoundFile(args.original) as source:
            for start in range(0, info.frames, block):
                cool_down()
                end = min(start+block, info.frames)
                begin = max(0, start-context)
                stop = min(info.frames, end+context)
                source.seek(begin)
                original = source.read(stop-begin, dtype='float32', always_2d=True)
                estimates = joint_chunked_inference(
                    model, torch.from_numpy(original.T.copy()), fs=48000,
                    chunk_seconds=12, overlap_seconds=2, device='cuda')
                trim = slice(start-begin, end-begin)
                outputs = {stem: array.numpy().T[trim] for stem, array in estimates.items()}
                files = {stem+'_estimate.wav': audio for stem, audio in outputs.items()}
                files['me_from_stems.wav'] = outputs['music']+outputs['sfx']
                files['residual_original_minus_speech.wav'] = subtract_audio(original[trim], outputs['speech'])
                for name, audio in files.items():
                    if audio.shape != (end-start, 2) or not np.isfinite(audio).all():
                        raise ValueError(f'Invalid output: {name}')
                    writers[name].write(audio)
                    stat = statistics[name]
                    stat['peak'] = max(stat['peak'], float(np.abs(audio).max()))
                    stat['sum_squares'] += float(np.square(audio.astype(np.float64)).sum())
                print(f'Exported {end/48000:.1f}/{info.frames/48000:.1f} seconds', flush=True)
    finally:
        for writer in writers.values():
            writer.close()
    for stat in statistics.values():
        stat['rms'] = (stat.pop('sum_squares')/(info.frames*2))**0.5
    manifest = dict(original=str(args.original), original_sha256=sha256(args.original),
                    checkpoint=str(args.checkpoint), checkpoint_sha256=sha256(args.checkpoint),
                    in_channels=2, channel_processing='joint L/R encoder and channel-specific complex masks',
                    frames=info.frames, sample_rate=48000, duration_seconds=info.duration,
                    precision='FP32', format='WAV float32', normalization=False, limiter=False,
                    inner_chunk_seconds=12, overlap_seconds=2, outer_block_seconds=60,
                    outer_context_seconds=2, files=statistics, complete=True)
    (args.out/'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print('Stereo separation complete:', args.out, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--original', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    separate(parser.parse_args())
