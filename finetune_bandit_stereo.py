#!/usr/bin/env python3
"""Pilot adaptation of mono BandIt to native stereo using approved speech/OST.

Source splits are inherited from pilot 02; its test is a reused holdout, not a
new independent test. No input from the practical video is used for training.
"""
import argparse
import copy
import json
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import soundfile as sf
import torch
from torch.utils.checkpoint import checkpoint_sequential

from finetune_bandit_pilot import PROJECT, SOURCE, RATE, save_json, cool_down
from finetune_bandit_v2 import linear_mix, audio_loss
from stereo_bandit import initialize_stereo

RETAINED = PROJECT/'dataset/retained_sources'


def decode(path, start, frames):
    result = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-threads', '1',
                             '-ss', str(start), '-i', str(path), '-t', str(frames/RATE),
                             '-ac', '2', '-ar', str(RATE), '-f', 'f32le', 'pipe:1'],
                            capture_output=True, check=True)
    audio = np.frombuffer(result.stdout, dtype='<f4').reshape(-1, 2).copy()
    if len(audio) < frames-2 or not np.isfinite(audio).all():
        raise ValueError(f'Short/invalid stereo source: {path}')
    return np.pad(audio[:frames], ((0, max(0, frames-len(audio))), (0, 0)))


def prepare(args):
    if (args.out/'dataset.json').exists():
        return
    old = json.loads((PROJECT/'experiments/bandit_pilot_02/dataset.json').read_text())
    music = {m['id']: m for m in old['music_sources']}
    manifest = dict(version=3, in_channels=2, seconds=old['seconds'], seed=args.seed,
                    parent='experiments/bandit_pilot_02/dataset.json', items=[],
                    note='Native stereo sources; common linear gains for both channels. '
                         'Existing pilot02 source splits. No SFX ground truth. Reused test holdout.')
    for index, item in enumerate(old['items']):
        frames = round(old['seconds']*RATE)
        speech = np.zeros((frames, 2), dtype=np.float32)
        parts = []
        for part in item['speech_parts']:
            path = RETAINED/Path(part['source']['path']).name
            audio = decode(path, 0, part['samples'])
            n = min(round(.005*RATE), len(audio)//2)
            ramp = np.linspace(0, 1, n, dtype=np.float32)[:, None]
            audio[:n] *= ramp
            audio[-n:] *= ramp[::-1]
            start = part['start_sample']
            speech[start:start+len(audio)] += audio
            parts.append(dict(path=str(path), start_sample=start, samples=len(audio)))
        m = music[item['music_id']]
        sa, ma, mixture, gains = linear_mix(speech, decode(m['path'], item['music_start'], frames),
                                             item['snr_db'], item['pure_music'])
        folder = args.out/'data'/item['split']/Path(item['folder']).name
        folder.mkdir(parents=True, exist_ok=True)
        for stem, audio in [('speech', sa), ('music', ma), ('mixture', mixture)]:
            sf.write(folder/f'{stem}.wav', audio, RATE, subtype='FLOAT')
        manifest['items'].append(dict(split=item['split'], folder=str(folder),
                                      pure_music=item['pure_music'], speech_parts=parts,
                                      music_source=m, music_start=item['music_start'], gains=gains))
        if index%40 == 0:
            print(f'Prepared stereo {index+1}/{len(old["items"])}', flush=True)
    save_json(args.out/'dataset.json', manifest)


def read_item(item, crop=None, swap=False):
    arrays = {}
    for stem in ('mixture', 'speech', 'music'):
        with sf.SoundFile(Path(item['folder'])/f'{stem}.wav') as f:
            if crop is not None:
                f.seek(crop)
            audio = f.read(4*RATE if crop is not None else -1, dtype='float32', always_2d=True)
        if swap:
            audio = audio[:, ::-1]
        arrays[stem] = torch.from_numpy(audio.T.copy())[None].cuda()
    return arrays


def predict(model, audio, training=False):
    if model.in_channels == 1 and audio.shape[1] == 2:
        channels = [predict(model, audio[:, c:c+1], training) for c in range(2)]
        return {s: torch.cat([c[s] for c in channels], dim=1) for s in channels[0]}
    x = model.stft(audio)
    z = model.band_split(x)
    if training:
        q = checkpoint_sequential(model.tf_model.seqband, 16, z, use_reentrant=False)
    else:
        q = model.tf_model(z)
    return {s: model.istft(x*model.mask_estim[s](q), audio.shape[-1]) for s in ('speech','music','sfx')}


def loss_parts(pred, data):
    wave = audio_loss(pred, data)
    # Explicit difference-channel supervision, scaled by mixture rather than a near-zero side target.
    side = sum(((pred[s][:, 0]-pred[s][:, 1])-(data[s][:, 0]-data[s][:, 1])).abs().mean()
               for s in ('speech', 'music'))/2/data['mixture'].abs().mean().clamp_min(.01)
    return wave + .1*side


@torch.no_grad()
def evaluate(model, teacher, items):
    model.eval()
    rows = []
    for item in items:
        data = read_item(item)
        pred = predict(model, data['mixture'])
        reference = predict(teacher, data['mixture'])['sfx']
        drift = (pred['sfx']-reference).abs().mean()/data['mixture'].abs().mean().clamp_min(.01)
        row = dict(pure=item['pure_music'], loss=float(loss_parts(pred, data)), sfx_drift=float(drift))
        for stem in ('music','speech'):
            if stem == 'speech' and item['pure_music']:
                continue
            row[stem+'_sdr'] = float(10*torch.log10(data[stem].square().mean().clamp_min(1e-12)/
                                                     (pred[stem]-data[stem]).square().mean().clamp_min(1e-12)))
        rows.append(row)
    result = dict(count=len(rows), loss=float(np.mean([r['loss'] for r in rows])),
                  sfx_drift=float(np.mean([r['sfx_drift'] for r in rows])),
                  mixed_music_sdr_db=float(np.mean([r['music_sdr'] for r in rows if not r['pure']])),
                  speech_sdr_db=float(np.mean([r['speech_sdr'] for r in rows if not r['pure']])),
                  pure_music_sdr_db=float(np.mean([r['music_sdr'] for r in rows if r['pure']])))
    result['selection_score'] = result['loss']+.2*result['sfx_drift']
    return result


def save_checkpoint(model, path, step):
    torch.save(dict(state_dict={k: v.detach().cpu() for k,v in model.state_dict().items()},
                    in_channels=2, step=step, source=str(SOURCE), task='native stereo adaptation'), path)


def train(args):
    if (args.out/'training.json').exists():
        raise ValueError('Training already exists; use a new output directory')
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    dataset = json.loads((args.out/'dataset.json').read_text())
    train_items = [i for i in dataset['items'] if i['split']=='train']
    val = [i for i in dataset['items'] if i['split']=='val']
    model = initialize_stereo(SOURCE).cuda()
    teacher = copy.deepcopy(model).eval().requires_grad_(False)
    for network in (model, teacher):
        for module in network.modules():
            if isinstance(module, torch.nn.RNNBase):
                module.flatten_parameters()
    model.requires_grad_(False)
    model.band_split.requires_grad_(True)
    for stem in ('speech', 'music'):
        model.mask_estim[stem].requires_grad_(True)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=2e-5, weight_decay=1e-4)
    report = dict(in_channels=2, steps=args.steps, seed=args.seed, crop_seconds=4,
                  trainable_parameters=sum(p.numel() for p in parameters),
                  trained='joint stereo band-split input and speech/music heads; frozen temporal backbone/SFX head',
                  baseline=evaluate(model, teacher, val), history=[], complete=False,
                  limitations='SFX consistency is against the initialized stereo teacher, not SFX truth. '
                              'Small synthetic corpus; reused pilot02 held-out source families.')
    report['best'] = dict(step=0, metrics=report['baseline'])
    save_checkpoint(model, args.out/'best.ckpt', 0)
    save_json(args.out/'training.json', report)
    started = time.monotonic()
    rng.shuffle(train_items)
    for step in range(1, args.steps+1):
        if step%5 == 1:
            cool_down()
        item = train_items[(step-1)%len(train_items)]
        data = read_item(item, crop=rng.randrange(0, 4*RATE+1), swap=bool(rng.randrange(2)))
        with torch.no_grad():
            teacher_sfx = predict(teacher, data['mixture'])['sfx']
        # Frozen cuDNN GRUs still need training mode to backpropagate to stereo inputs.
        model.train()
        optimizer.zero_grad(set_to_none=True)
        pred = predict(model, data['mixture'], training=True)
        loss = loss_parts(pred, data)+.2*(pred['sfx']-teacher_sfx).abs().mean()/data['mixture'].abs().mean().clamp_min(.01)
        if not torch.isfinite(loss):
            raise ValueError('Non-finite loss')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(parameters, 1, error_if_nonfinite=True)
        optimizer.step()
        if step%10 == 0 or step==1:
            print(f'Stereo {step}/{args.steps}: loss {float(loss.detach()):.5f}, grad {norm:.4f}, '
                  f'VRAM {torch.cuda.max_memory_allocated()/1024**3:.2f}GiB, elapsed {time.monotonic()-started:.0f}s', flush=True)
        if step%50 == 0 or step==args.steps:
            metrics = evaluate(model, teacher, val)
            report['history'].append(dict(step=step, validation=metrics))
            if metrics['selection_score'] < report['best']['metrics']['selection_score']:
                report['best'] = dict(step=step, metrics=metrics)
                save_checkpoint(model, args.out/'best.ckpt', step)
            save_checkpoint(model, args.out/'last.ckpt', step)
            save_json(args.out/'training.json', report)
            print('Validation:', metrics, flush=True)
    model.load_state_dict(torch.load(args.out/'best.ckpt', weights_only=False)['state_dict'], strict=True)
    test = [i for i in dataset['items'] if i['split']=='test']
    report['test_initialized_stereo'] = evaluate(teacher, teacher, test)
    report['test_best_stereo'] = evaluate(model, teacher, test)
    report['complete'] = True
    report['elapsed_seconds'] = time.monotonic()-started
    report['peak_vram_gib'] = torch.cuda.max_memory_allocated()/1024**3
    save_json(args.out/'training.json', report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=PROJECT/'experiments/bandit_stereo_01')
    parser.add_argument('--stage', choices=['prepare','train','all'], default='all')
    parser.add_argument('--steps', type=int, default=200)
    parser.add_argument('--seed', type=int, default=2028)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    if args.stage in ('prepare','all'):
        prepare(args)
    if args.stage in ('train','all'):
        train(args)
