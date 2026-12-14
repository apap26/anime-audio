#!/usr/bin/env python3
"""Small speech/music mask-head fine-tune, frozen backbone and SFX head.

Uses only human-approved original speech. No SFX supervision is claimed.
Train and validation separate speech franchises and entire music albums.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import random
import re
import subprocess
import sys
import time

import numpy as np
import soundfile as sf
import torch

PROJECT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT/'bandit-v2-Wolfram'))
from simple_inference import create_model, simple_chunked_inference

RATE = 48000
STEMS = ['speech', 'music', 'sfx']
SOURCE = PROJECT/'bandit-v2-Wolfram/models/checkpoint-multi.ckpt'


def save_json(path, data):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding='utf-8')
    temporary.replace(path)


def family(group):
    if group.startswith('Fate'):
        return 'Fate'
    if group.startswith('Honzuki'):
        return 'Honzuki'
    return re.split(r'\s+-\s+Ani(?:Libria|Liberty)', group, maxsplit=1)[0]


def segment(path, start, seconds):
    result = subprocess.run(['ffmpeg', '-nostdin', '-v', 'error', '-threads', '1',
                             '-ss', str(start), '-i', str(path), '-t', str(seconds),
                             '-ac', '1', '-ar', str(RATE), '-f', 'f32le', 'pipe:1'],
                            capture_output=True, check=True)
    audio = np.frombuffer(result.stdout, dtype='<f4').copy()
    n = round(seconds*RATE)
    if len(audio) < n-2 or not np.isfinite(audio).all():
        raise ValueError(f'Invalid/short source: {path}')
    return np.pad(audio[:n], (0, max(0, n-len(audio))))


def mix(speech, music, snr_db):
    srms, mrms = [float(np.sqrt(np.mean(x.astype(np.float64)**2))) for x in (speech, music)]
    if min(srms, mrms) < 1e-5:
        raise ValueError('Silent source segment')
    speech_gain = 0.04/srms
    music_gain = 0.04 * 10**(-snr_db/20) / mrms
    speech, music = speech*speech_gain, music*music_gain
    scale = min(1, 0.90/max(np.max(np.abs(speech+music)), np.max(np.abs(speech)), np.max(np.abs(music)), 1e-9))
    speech, music = speech*scale, music*scale
    return speech, music, speech+music, dict(speech_gain=speech_gain*scale, music_gain=music_gain*scale)


def prepare(args):
    manifest_path = args.out/'dataset.json'
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text())
        if (old['seed'] != args.seed or old['seconds'] != args.seconds or
                sum(x['split']=='train' for x in old['items']) != args.train_examples or
                sum(x['split']=='val' for x in old['items']) != args.val_examples):
            raise ValueError('Prepared dataset parameters differ; use a new --out directory')
        print('Using existing frozen dataset:', manifest_path, flush=True)
        return
    rows = json.loads(args.reviews.read_text())
    speech = []
    for row in rows:
        if row['label'] != 'clean':
            continue
        item = row['item_metadata']
        path = args.candidates/Path(item['path']).name
        if not path.is_file():
            raise ValueError(f'Approved speech file missing: {path}')
        speech.append(dict(path=str(path), family=family(item['group']), metadata=item))
    groups = sorted({s['family'] for s in speech})
    if len(groups) < 3:
        raise ValueError('Need at least 3 independent speech families')
    rng = random.Random(args.seed)
    rng.shuffle(groups)
    val_groups = set(groups[:max(1, round(len(groups)*0.2))])
    pools = {'train': [s for s in speech if s['family'] not in val_groups],
             'val': [s for s in speech if s['family'] in val_groups]}
    music = []
    for path in sorted(args.music.rglob('*.info.json')):
        info = json.loads(path.read_text())
        # Entire Just Because album is held out. Vocal single is excluded.
        if re.search(r'Skyclad|Technovision|Unmei no Farfalla|Another Heaven|Masquerade|Ringing', info.get('title',''), re.I):
            continue
        audio = path.with_name(path.name.removesuffix('.info.json')+'.flac')
        if not audio.exists():
            continue
        if float(info.get('duration') or 0) < 30:
            continue
        music.append(dict(path=str(audio), id=info['id'], title=info['title'], duration=float(info['duration']),
                          split='val' if info['id']=='0kWD_fZpGGI' else 'train'))
    if not all(any(m['split']==split for m in music) for split in ('train', 'val')):
        raise ValueError('Need downloaded training albums and the held-out Just Because album')
    manifest = dict(seed=args.seed, sample_rate=RATE, seconds=args.seconds,
                    speech_validation_families=sorted(val_groups), speech_counts={k:len(v) for k,v in pools.items()},
                    music_sources=music, sources_note='User-supplied OST recordings, not independently certified instrumental throughout.',
                    task='speech+music mixtures; SFX absent. Frozen backbone and SFX head.', items=[])
    for split, count in [('train', args.train_examples), ('val', args.val_examples)]:
        mpool = [m for m in music if m['split']==split]
        def music_family(item):
            title = item['title'].lower()
            return next((name for name in ('steins','toaru','tensei','youjo','just because') if name in title), item['id'])
        mgroups = {name: [m for m in mpool if music_family(m)==name] for name in {music_family(m) for m in mpool}}
        mkeys = sorted(mgroups)
        for index in range(count):
            # Try another segment if a particular source contains a silent gap.
            for attempt in range(20):
                s = rng.choice(pools[split])
                m = rng.choice(mgroups[rng.choice(mkeys)])
                slen = sf.info(s['path']).duration
                sstart = rng.uniform(0, max(0, slen-args.seconds))
                mstart = rng.uniform(2, m['duration']-args.seconds-2)
                snr = rng.uniform(-3, 12)
                try:
                    sa, ma, mixture, gains = mix(segment(s['path'], sstart, args.seconds),
                                                 segment(m['path'], mstart, args.seconds), snr)
                    break
                except ValueError:
                    if attempt==19:
                        raise
            folder = args.out/'data'/split/f'{index:05d}'
            folder.mkdir(parents=True, exist_ok=True)
            for stem, data in [('speech',sa), ('music',ma), ('mixture',mixture)]:
                sf.write(folder/f'{stem}.wav', data, RATE, subtype='FLOAT')
            manifest['items'].append(dict(split=split, folder=str(folder), speech_source=s,
                                          speech_offset=sstart, music_id=m['id'], music_offset=mstart,
                                          speech_to_music_db=snr, gains=gains))
            if index%50==0:
                print(f'Prepared {split} {index+1}/{count}', flush=True)
    save_json(manifest_path, manifest)
    print('Dataset prepared:', manifest['speech_counts'], 'validation families:', sorted(val_groups), flush=True)


def load_model(path):
    model = create_model(STEMS)
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)
    state = checkpoint.get('state_dict', checkpoint)
    if any(k.startswith('model.') for k in state):
        state = {k.removeprefix('model.'):v for k,v in state.items() if k.startswith('model.')}
    model.load_state_dict(state, strict=True)
    return model


def read_item(item, device):
    arrays = {stem: torch.from_numpy(sf.read(Path(item['folder'])/f'{stem}.wav', dtype='float32')[0])[None,None,:].to(device)
              for stem in ('mixture', 'speech', 'music')}
    return arrays


def predictions(model, audio):
    with torch.no_grad():
        x = model.stft(audio)
        _, q, length = model.encode({'mixture': {'audio': audio, 'spectrogram': x}})
    return {s: model.istft(x*model.mask_estim[s](q).to(x.dtype), length) for s in ('speech', 'music')}


def loss_value(predicted, targets):
    return sum((predicted[s]-targets[s]).abs().mean()/targets[s].abs().mean().clamp_min(1e-4)
               for s in ('speech', 'music'))/2


@torch.no_grad()
def evaluate(model, items, device):
    scores = {s:[] for s in ('speech', 'music')}
    losses = []
    for item in items:
        data = read_item(item, device)
        predicted = predictions(model, data['mixture'])
        losses.append(float(loss_value(predicted, data)))
        for stem in scores:
            ratio = data[stem].square().mean()/(predicted[stem]-data[stem]).square().mean().clamp_min(1e-12)
            scores[stem].append(float(10*torch.log10(ratio.clamp_min(1e-12))))
    return dict(normalized_l1=float(np.mean(losses)),
                waveform_sdr_db={s:float(np.mean(v)) for s,v in scores.items()}, count=len(items))


def checkpoint(model, path, step, **extra):
    # Compatible with simple_inference.py. Original checkpoint is never overwritten.
    temporary = path.with_suffix('.tmp')
    torch.save(dict(state_dict={'model.'+k:v.detach().cpu() for k,v in model.state_dict().items()},
                    pilot_step=step, **extra), temporary)
    temporary.replace(path)


def cool_down():
    for _ in range(60):
        try:
            result = subprocess.run(['nvidia-smi','--query-gpu=temperature.gpu','--format=csv,noheader,nounits'],
                                    check=True, capture_output=True, text=True, timeout=10)
            temp = float(result.stdout.splitlines()[0])
        except (OSError, ValueError, subprocess.SubprocessError):
            return
        if temp < 78:
            return
        print(f'GPU {temp}C; cooling for 10s', flush=True)
        time.sleep(10)
    raise RuntimeError('GPU remained hot for 10 minutes; checkpoint retained')


def train(args):
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    manifest = json.loads((args.out/'dataset.json').read_text())
    train_items = [x for x in manifest['items'] if x['split']=='train']
    val_items = [x for x in manifest['items'] if x['split']=='val']
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA unavailable; no automatic CPU training fallback')
    if (args.out/'last.ckpt').exists() and not args.resume:
        raise ValueError('Training already exists; use --resume or another output directory')
    model = load_model(args.out/'last.ckpt' if args.resume else SOURCE).eval().cuda()
    for param in model.parameters():
        param.requires_grad_(False)
    for stem in ('speech','music'):
        for param in model.mask_estim[stem].parameters():
            param.requires_grad_(True)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.lr, weight_decay=0.0001)
    start = 0
    if args.resume:
        state = torch.load(args.out/'optimizer.pt', map_location='cpu', weights_only=False)
        optimizer.load_state_dict(state['optimizer'])
        start = state['step']
        if start != torch.load(args.out/'last.ckpt',map_location='cpu',weights_only=False)['pilot_step']:
            raise ValueError('Checkpoint/optimizer step mismatch')
    report_path = args.out/'training.json'
    report = json.loads(report_path.read_text()) if args.resume else dict(
        base_checkpoint=str(SOURCE), trainable='speech/music mask heads only; backbone and SFX frozen',
        parameters=sum(p.numel() for p in parameters), lr=args.lr, accumulation=args.accumulation,
        seed=args.seed, history=[])
    if not args.resume:
        report['baseline'] = evaluate(model, val_items, 'cuda')
        report['best'] = dict(step=0, metrics=report['baseline'])
        checkpoint(model, args.out/'best.ckpt', 0)
        save_json(report_path, report)
        print('Baseline:', report['baseline'], flush=True)
    started = time.monotonic()
    for step in range(start+1, args.steps+1):
        if step%10==1:
            cool_down()
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for micro in range(args.accumulation):
            item = train_items[((step-1)*args.accumulation+micro)%len(train_items)]
            data = read_item(item, 'cuda')
            pred = predictions(model, data['mixture'])
            loss = loss_value(pred, data)
            if not torch.isfinite(loss):
                raise ValueError('Non-finite training loss')
            (loss/args.accumulation).backward()
            losses.append(float(loss.detach()))
        norm = torch.nn.utils.clip_grad_norm_(parameters, 1, error_if_nonfinite=True)
        optimizer.step()
        if step%10==0 or step==1:
            print(f'Step {step}/{args.steps} loss={np.mean(losses):.5f} grad={norm:.3f} '
                  f'VRAM={torch.cuda.max_memory_allocated()/1024**3:.2f}GiB', flush=True)
        if step%50==0 or step==args.steps:
            metrics = evaluate(model, val_items, 'cuda')
            report['history'].append(dict(step=step, metrics=metrics))
            if metrics['normalized_l1'] < report['best']['metrics']['normalized_l1']:
                report['best'] = dict(step=step, metrics=metrics)
                checkpoint(model, args.out/'best.ckpt', step)
            checkpoint(model, args.out/'last.ckpt', step)
            torch.save(dict(optimizer=optimizer.state_dict(),step=step), args.out/'optimizer.pt')
            report.update(last_step=step, last_validation=metrics, last_run_seconds=time.monotonic()-started)
            save_json(report_path, report)
            print('Validation:', metrics, 'best step:',report['best']['step'], flush=True)
        time.sleep(0.1)


def compare(args):
    manifest = json.loads((args.out/'dataset.json').read_text())
    val_items = [x for x in manifest['items'] if x['split']=='val']
    out = args.out/'comparison'
    out.mkdir(exist_ok=True)
    results = {}
    real = None
    if args.real.is_file():
        # Same twenty-second source region for both models; no clean real target exists.
        data = segment(args.real, 30, 20)
        sf.write(out/'real_original.wav',data,RATE,subtype='FLOAT')
        real = torch.from_numpy(data)[None,:]
    base_state = torch.load(SOURCE,map_location='cpu',weights_only=False)['state_dict']
    tuned_state = torch.load(args.out/'last.ckpt',map_location='cpu',weights_only=False)['state_dict']
    frozen = [k for k in tuned_state if not k.startswith(('model.mask_estim.speech.', 'model.mask_estim.music.'))]
    results['frozen_weights_unchanged'] = all(torch.equal(base_state[k],tuned_state[k]) for k in frozen)
    if not results['frozen_weights_unchanged']:
        raise ValueError('Frozen backbone or SFX weights changed unexpectedly')
    for label, path in [('baseline', SOURCE), ('finetuned_last', args.out/'last.ckpt')]:
        model = load_model(path).eval().cuda()
        results[label] = evaluate(model,val_items,'cuda')
        for index,item in enumerate(val_items[:3]):
            data = read_item(item,'cuda')
            with torch.no_grad():
                pred = predictions(model,data['mixture'])
            for stem in ('speech','music'):
                sf.write(out/f'val_{index:02d}_{label}_{stem}.wav',pred[stem][0,0].cpu().numpy(),RATE,subtype='FLOAT')
                if label=='baseline':
                    sf.write(out/f'val_{index:02d}_target_{stem}.wav',data[stem][0,0].cpu().numpy(),RATE,subtype='FLOAT')
            if label=='baseline':
                sf.write(out/f'val_{index:02d}_mixture.wav',data['mixture'][0,0].cpu().numpy(),RATE,subtype='FLOAT')
        if real is not None:
            estimates = simple_chunked_inference(model,real,fs=RATE,chunk_seconds=10,overlap_seconds=2,
                                                 device='cuda',use_half=False)
            for stem,audio in estimates.items():
                sf.write(out/f'real_{label}_{stem}.wav',audio[0].numpy(),RATE,subtype='FLOAT')
            sf.write(out/f'real_{label}_me.wav',(estimates['music']+estimates['sfx'])[0].numpy(),RATE,subtype='FLOAT')
        del model
        torch.cuda.empty_cache()
    results['scope'] = 'Pilot mask-head adaptation on speech+music only. No SFX training. Waveform SDR is not BSS Eval SDR. Real audio has no ground-truth score.'
    results['real_source'] = dict(path=str(args.real),start_seconds=30,end_seconds=50,mono_downmix=True)
    save_json(out/'metrics.json',results)
    print(json.dumps(results,indent=2),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=['prepare','train','compare','all'], default='all')
    parser.add_argument('--out',type=Path,default=PROJECT/'experiments/bandit_pilot_01')
    parser.add_argument('--reviews',type=Path,default=PROJECT/'dataset/ratings.json')
    parser.add_argument('--candidates',type=Path,default=PROJECT/'dataset/speech_candidates')
    parser.add_argument('--music',type=Path,default=PROJECT/'dataset/music_inbox')
    parser.add_argument('--real',type=Path,default=PROJECT/'dataset/original.wav')
    parser.add_argument('--seconds',type=float,default=2)
    parser.add_argument('--train-examples',type=int,default=400)
    parser.add_argument('--val-examples',type=int,default=16)
    parser.add_argument('--steps',type=int,default=200)
    parser.add_argument('--accumulation',type=int,default=2)
    parser.add_argument('--lr',type=float,default=1e-5)
    parser.add_argument('--seed',type=int,default=2026)
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    if not 1 <= args.seconds <= 2 or min(args.train_examples,args.val_examples,args.steps,args.accumulation)<1:
        parser.error('Pilot supports 1–2s clips and positive sample/step counts')
    args.out.mkdir(parents=True,exist_ok=True)
    for stage, function in [('prepare',prepare),('train',train),('compare',compare)]:
        if args.stage in ('all',stage):
            function(args)


if __name__=='__main__':
    main()
