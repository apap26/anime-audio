#!/usr/bin/env python3
"""Float32 separation and aligned subtraction for manual dialogue cleanup."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from finetune_bandit_pilot import load_model, cool_down
from simple_inference import simple_chunked_inference


def subtract_audio(original, speech, gain_db=0, offset_samples=0):
    if original.shape != speech.shape:
        raise ValueError('Audio shapes differ: export the same full range, sample rate and channels')
    if not np.isfinite(gain_db) or not abs(offset_samples)<len(original):
        raise ValueError('Invalid gain or offset')
    aligned = np.zeros_like(speech)
    if offset_samples>0:
        aligned[offset_samples:] = speech[:-offset_samples]
    elif offset_samples<0:
        aligned[:offset_samples] = speech[-offset_samples:]
    else:
        aligned[:] = speech
    return original-aligned*(10**(gain_db/20))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for data in iter(lambda:handle.read(1024*1024),b''):
            digest.update(data)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command',required=True)
    separate = commands.add_parser('separate')
    separate.add_argument('--original',type=Path,required=True)
    separate.add_argument('--checkpoint',type=Path,required=True)
    separate.add_argument('--out',type=Path,required=True)
    subtract = commands.add_parser('subtract')
    subtract.add_argument('--original',type=Path,required=True)
    subtract.add_argument('--speech',type=Path,required=True)
    subtract.add_argument('--out',type=Path,required=True)
    subtract.add_argument('--gain-db',type=float,default=0)
    subtract.add_argument('--offset-samples',type=int,default=0,
                          help='Positive places speech later; negative moves it earlier, zero-filled')
    args = parser.parse_args()
    original,rate = sf.read(args.original,dtype='float32',always_2d=True)
    if not len(original) or not np.isfinite(original).all():
        parser.error('Empty or non-finite original audio')
    if args.command=='subtract':
        speech,speech_rate = sf.read(args.speech,dtype='float32',always_2d=True)
        if rate!=speech_rate:
            parser.error('Sample rates differ; do not silently resample for phase subtraction')
        if args.out.exists():
            parser.error('Output already exists; use a new filename')
        result = subtract_audio(original,speech,args.gain_db,args.offset_samples)
        sf.write(args.out,result,rate,subtype='FLOAT')
        print(f'Subtraction saved: {args.out}; no normalization or limiter')
        return
    if args.out.exists() and any(args.out.iterdir()):
        parser.error('Output directory is not empty; use a new directory')
    if rate!=48000 or original.shape[1]!=2:
        parser.error('This separation workflow expects stereo 48kHz; provide an explicitly converted reference')
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    cool_down()
    model = load_model(args.checkpoint).eval().cuda()
    outputs = {stem:np.zeros_like(original) for stem in ('speech','music','sfx')}
    for channel in range(original.shape[1]):
        estimates = simple_chunked_inference(model,torch.from_numpy(original[:,channel].copy())[None,:],
                                             fs=rate,chunk_seconds=15,overlap_seconds=2,device='cuda',use_half=False)
        for stem in outputs:
            outputs[stem][:,channel] = estimates[stem][0].numpy()
    files = {'original_reference.wav':original,
             **{stem+'_estimate.wav':audio for stem,audio in outputs.items()},
             'residual_original_minus_speech.wav':subtract_audio(original,outputs['speech']),
             'me_from_stems.wav':outputs['music']+outputs['sfx']}
    for name,audio in files.items():
        if not np.isfinite(audio).all() or audio.shape!=original.shape:
            raise ValueError(f'Invalid output: {name}')
        sf.write(args.out/name,audio,rate,subtype='FLOAT')
    manifest = dict(original=str(args.original),original_sha256=sha256(args.original),
                    checkpoint=str(args.checkpoint),checkpoint_sha256=sha256(args.checkpoint),
                    frames=len(original),sample_rate=rate,channels=original.shape[1],
                    duration_seconds=len(original)/rate,format='WAV PCM float32',model_precision='FP32',
                    chunk=15,overlap=2,normalization=False,limiter=False,
                    files={name:dict(peak=float(np.max(np.abs(audio))),rms=float(np.sqrt(np.mean(audio.astype(np.float64)**2))))
                           for name,audio in files.items()})
    (args.out/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
    print(json.dumps(manifest,indent=2,ensure_ascii=False))


if __name__=='__main__':
    main()
