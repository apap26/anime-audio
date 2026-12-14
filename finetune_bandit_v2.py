#!/usr/bin/env python3
"""Controlled long-context / spectral-loss / last-block BandIt ablations."""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import re
import time

import numpy as np
import soundfile as sf
import torch
from torch.utils.checkpoint import checkpoint as activation_checkpoint

from finetune_bandit_pilot import (PROJECT, SOURCE, RATE, load_model, family, segment,
                                  mix, checkpoint, save_json, cool_down)

VARIANTS = {
    'long': dict(spectral=False, tail=False),
    'spectral': dict(spectral=True, tail=False),
    'tail': dict(spectral=True, tail=True),
}


def music_group(title):
    title = title.lower()
    return next((name for name in ('steins', 'toaru', 'tensei', 'youjo', 'just because') if name in title), title)


def linear_mix(speech, music, snr, pure=False):
    if not pure:
        return mix(speech, music, snr)
    rms = float(np.sqrt(np.mean(music.astype(np.float64)**2)))
    if rms < 1e-5:
        raise ValueError('Silent music')
    gain = 0.04/rms
    gain *= min(1, 0.9/max(float(np.max(np.abs(music*gain))), 1e-12))
    m = music*gain
    s = np.zeros_like(m)
    return s, m, s+m, dict(speech_gain=0, music_gain=gain)


def fade(audio):
    audio = audio.copy()
    n = min(round(0.005*RATE), len(audio)//2)
    if n:
        ramp = np.linspace(0, 1, n, dtype=np.float32)
        audio[:n] *= ramp
        audio[-n:] *= ramp[::-1]
    return audio


def prepare(args):
    manifest_path = args.out/'dataset.json'
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        if existing['seed'] != args.seed or existing['seconds'] != args.seconds:
            raise ValueError('Dataset settings differ; use a new output directory')
        print('Using frozen dataset:', manifest_path, flush=True)
        return
    rows = json.loads(args.reviews.read_text())
    pools = {split: [] for split in ('train', 'val', 'test')}
    for row in rows:
        if row['label'] != 'clean':
            continue
        item = row['item_metadata']
        group = family(item['group'])
        split = 'val' if group=='Honzuki' else 'test' if group=='Gimai Seikatsu' else 'train'
        path = args.candidates/Path(item['path']).name
        if not path.is_file():
            raise ValueError(f'Missing approved speech: {path}')
        pools[split].append(dict(path=str(path), family=group, metadata=item))
    music = []
    for path in sorted(args.music.rglob('*.info.json')):
        info = json.loads(path.read_text())
        audio = path.with_name(path.name.removesuffix('.info.json')+'.flac')
        if (not audio.is_file() or float(info.get('duration') or 0)<30 or
                re.search(r'Skyclad|Technovision|Unmei no Farfalla|Another Heaven|Masquerade|Ringing',info.get('title',''),re.I)):
            continue
        group = music_group(info['title'])
        split = 'val' if group=='just because' else 'test' if group=='youjo' else 'train'
        music.append(dict(path=str(audio), id=info['id'], title=info['title'], family=group,
                          duration=float(info['duration']), split=split))
    for split in pools:
        if not pools[split] or not any(m['split']==split for m in music):
            raise ValueError(f'Empty source pool: {split}')
    rng = random.Random(args.seed)
    manifest = dict(version=2, created_utc=datetime.now(timezone.utc).isoformat(), seconds=args.seconds,
                    seed=args.seed, reviews_sha256=hashlib.sha256(args.reviews.read_bytes()).hexdigest(),
                    speech_sources=pools, music_sources=music, items=[],
                    note='Only approved clean original speech. Short utterances placed in 8-second music, not time-stretched. '
                         'No SFX ground truth. 25% pure music. Entire speech families and music titles held out.')
    for split, count in [('train',400),('val',32),('test',32)]:
        mpool = [m for m in music if m['split']==split]
        mgroups = {group:[m for m in mpool if m['family']==group] for group in sorted({m['family'] for m in mpool})}
        for index in range(count):
            pure = index%4==0
            for attempt in range(20):
                m = rng.choice(mgroups[rng.choice(list(mgroups))])
                mstart = rng.uniform(2,m['duration']-args.seconds-2)
                speech = np.zeros(round(args.seconds*RATE),dtype=np.float32)
                parts = []
                if not pure:
                    first = rng.choice(pools[split])
                    related = [s for s in pools[split] if s['family']==first['family']]
                    utterances = [first, rng.choice(related)]
                    position = rng.uniform(0.1,0.5)
                    for source in utterances:
                        length = min(sf.info(source['path']).duration,args.seconds-0.2)
                        if position+length > args.seconds-0.1:
                            break
                        audio = fade(segment(source['path'],0,length))
                        start = round(position*RATE)
                        speech[start:start+len(audio)] += audio
                        parts.append(dict(source=source,start_sample=start,samples=len(audio),fade_seconds=0.005))
                        position += length+rng.uniform(0.2,0.6)
                snr = rng.uniform(-3,12)
                try:
                    sa,ma,mixture,gains = linear_mix(speech,segment(m['path'],mstart,args.seconds),snr,pure)
                    break
                except ValueError:
                    if attempt==19:
                        raise
            folder = args.out/'data'/split/f'{index:05d}'
            folder.mkdir(parents=True,exist_ok=True)
            for stem,array in [('speech',sa),('music',ma),('mixture',mixture)]:
                sf.write(folder/f'{stem}.wav',array,RATE,subtype='FLOAT')
            manifest['items'].append(dict(split=split,folder=str(folder),pure_music=pure,
                                          speech_parts=parts,music_id=m['id'],music_start=mstart,
                                          snr_db=snr,gains=gains))
            if index%50==0:
                print(f'Prepared {split}: {index+1}/{count}',flush=True)
    save_json(manifest_path,manifest)
    print('Speech source counts:',{k:len(v) for k,v in pools.items()},flush=True)


class Adapter:
    def __init__(self, model, tail=False):
        self.model = model
        self.tail = tail
        self.tail_start = len(model.tf_model.seqband)-4
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        for stem in ('speech','music'):
            for parameter in model.mask_estim[stem].parameters():
                parameter.requires_grad_(True)
        self.teacher_tail = copy.deepcopy(model.tf_model.seqband[self.tail_start:]).eval()
        self.teacher_tail.requires_grad_(False)
        for module in self.teacher_tail.modules():
            if isinstance(module,torch.nn.RNNBase):
                module.flatten_parameters()
        if tail:
            model.tf_model.seqband[self.tail_start:].requires_grad_(True)
        self.mode(False)

    def mode(self, training):
        self.model.eval()
        if training and self.tail:
            # cuDNN RNN backward requires a forward in train mode.
            self.model.tf_model.seqband[self.tail_start:].train()

    def forward(self, audio):
        model = self.model
        with torch.no_grad():
            x = model.stft(audio)
            z = model.band_split(x)
            z = model.tf_model.seqband[:self.tail_start](z)
            teacher_q = self.teacher_tail(z)
            teacher_sfx = model.istft(x*model.mask_estim['sfx'](teacher_q).to(x.dtype),audio.shape[-1])
        if self.tail:
            tail = model.tf_model.seqband[self.tail_start:]
            q = activation_checkpoint(tail,z,use_reentrant=False) if torch.is_grad_enabled() else tail(z)
        else:
            q = teacher_q
        outputs = {s:model.istft(x*model.mask_estim[s](q).to(x.dtype),audio.shape[-1])
                   for s in ('speech','music')}
        outputs['sfx'] = (model.istft(x*model.mask_estim['sfx'](q).to(x.dtype),audio.shape[-1])
                          if self.tail else teacher_sfx)
        return outputs, teacher_sfx


def item_data(item):
    return {s:torch.from_numpy(sf.read(Path(item['folder'])/f'{s}.wav',dtype='float32')[0])[None,None,:].cuda()
            for s in ('mixture','speech','music')}


def audio_loss(predicted,data):
    # Defined also for the silent speech target in a pure-music example.
    return sum((predicted[s]-data[s]).abs().mean()/data[s].abs().mean().clamp_min(0.01)
               for s in ('speech','music'))/2


def spectral_loss(predicted,target):
    losses = []
    for size in (512,1024,2048):
        window = torch.hann_window(size,device=predicted.device)
        p = torch.stft(predicted[:,0],size,hop_length=size//4,window=window,return_complex=True,normalized=True).abs()
        t = torch.stft(target[:,0],size,hop_length=size//4,window=window,return_complex=True,normalized=True).abs()
        convergence = torch.linalg.vector_norm(p-t)/torch.linalg.vector_norm(t).clamp_min(0.1)
        logarithmic = (torch.log1p(10*p)-torch.log1p(10*t)).abs().mean()
        losses.append(convergence+logarithmic)
    return sum(losses)/len(losses)


@torch.no_grad()
def evaluate(adapter,items):
    adapter.mode(False)
    records = []
    for item in items:
        data = item_data(item)
        pred, teacher_sfx = adapter.forward(data['mixture'])
        record = dict(pure_music=item['pure_music'],audio_loss=float(audio_loss(pred,data)),
                      sfx_drift=float((pred['sfx']-teacher_sfx).abs().mean()/data['mixture'].abs().mean().clamp_min(0.01)),
                      music_sdr=float(10*torch.log10(data['music'].square().mean()/(pred['music']-data['music']).square().mean().clamp_min(1e-12))))
        if item['pure_music']:
            record['speech_leak_db'] = float(10*torch.log10(pred['speech'].square().mean().clamp_min(1e-12)/data['mixture'].square().mean().clamp_min(1e-12)))
        else:
            record['speech_sdr'] = float(10*torch.log10(data['speech'].square().mean()/(pred['speech']-data['speech']).square().mean().clamp_min(1e-12)))
        records.append(record)
    def average(key, condition=lambda r:True):
        values = [r[key] for r in records if key in r and condition(r)]
        return float(np.mean(values))
    result = dict(count=len(records),audio_loss=average('audio_loss'),
                  mixed_music_sdr_db=average('music_sdr',lambda r:not r['pure_music']),
                  mixed_speech_sdr_db=average('speech_sdr'),
                  pure_music_sdr_db=average('music_sdr',lambda r:r['pure_music']),
                  pure_music_speech_leak_db=average('speech_leak_db'),sfx_drift=average('sfx_drift'))
    result['selection_score'] = result['audio_loss']+0.2*result['sfx_drift']
    return result


def parameter_groups(adapter,lr,tail_lr):
    heads = [p for s in ('speech','music') for p in adapter.model.mask_estim[s].parameters()]
    groups = [dict(params=heads,lr=lr)]
    if adapter.tail:
        groups.append(dict(params=list(adapter.model.tf_model.seqband[adapter.tail_start:].parameters()),lr=tail_lr))
    return groups


def run_variant(args,name,steps=None,output=None):
    config = VARIANTS[name]
    out = output or args.out/name
    out.mkdir(parents=True,exist_ok=True)
    requested = dict(head_lr=args.lr,tail_lr=args.tail_lr,seed=args.seed,accumulation=args.accumulation,
                     dataset_sha256=hashlib.sha256((args.out/'dataset.json').read_bytes()).hexdigest())
    if (out/'training.json').exists() and output is None:
        report = json.loads((out/'training.json').read_text())
        if report.get('complete') and report.get('steps')==args.steps and report.get('requested')==requested:
            print('Already completed:',name,flush=True)
            return
        raise ValueError('Partial/incompatible training exists; choose another output directory')
    data = json.loads((args.out/'dataset.json').read_text())
    train = [item for item in data['items'] if item['split']=='train']
    val = [item for item in data['items'] if item['split']=='val']
    torch.manual_seed(args.seed)
    model = load_model(SOURCE).cuda()
    adapter = Adapter(model,config['tail'])
    optimizer = torch.optim.AdamW(parameter_groups(adapter,args.lr,args.tail_lr),weight_decay=1e-4)
    parameters = [p for p in model.parameters() if p.requires_grad]
    report = dict(variant=name,configuration=config,requested=requested,head_lr=args.lr,tail_lr=args.tail_lr,
                  seconds=data['seconds'],accumulation=args.accumulation,
                  baseline=evaluate(adapter,val),history=[],complete=False,
                  trainable_parameters=sum(p.numel() for p in parameters),steps=steps or args.steps)
    report['best'] = dict(step=0,metrics=report['baseline'])
    checkpoint(model,out/'best.ckpt',0,variant=name)
    save_json(out/'training.json',report)
    started = time.monotonic()
    for step in range(1,(steps or args.steps)+1):
        if step%5==1:
            cool_down()
        adapter.mode(True)
        optimizer.zero_grad(set_to_none=True)
        losses = []
        for micro in range(args.accumulation):
            item = train[((step-1)*args.accumulation+micro)%len(train)]
            batch = item_data(item)
            pred, teacher_sfx = adapter.forward(batch['mixture'])
            loss = audio_loss(pred,batch)
            if config['spectral']:
                # A zero speech target is handled by waveform loss, not unstable spectral ratios.
                stems = ('music',) if item['pure_music'] else ('speech','music')
                loss = loss+0.1*sum(spectral_loss(pred[s],batch[s]) for s in stems)/len(stems)
            loss = loss+0.2*(pred['sfx']-teacher_sfx).abs().mean()/batch['mixture'].abs().mean().clamp_min(0.01)
            if not torch.isfinite(loss):
                raise ValueError('Non-finite loss')
            (loss/args.accumulation).backward()
            losses.append(float(loss.detach()))
        norm = torch.nn.utils.clip_grad_norm_(parameters,1,error_if_nonfinite=True)
        optimizer.step()
        if step%10==0 or step==1:
            print(f'{name} {step}/{steps or args.steps}: loss {np.mean(losses):.5f}; '
                  f'grad {norm:.4f}; VRAM {torch.cuda.max_memory_allocated()/1024**3:.2f}GiB',flush=True)
        if step%50==0 or step==(steps or args.steps):
            metrics = evaluate(adapter,val)
            report['history'].append(dict(step=step,validation=metrics))
            if metrics['selection_score']<report['best']['metrics']['selection_score']:
                report['best'] = dict(step=step,metrics=metrics)
                checkpoint(model,out/'best.ckpt',step,variant=name)
            checkpoint(model,out/'last.ckpt',step,variant=name)
            report.update(elapsed_seconds=time.monotonic()-started,peak_vram_gib=torch.cuda.max_memory_allocated()/1024**3)
            save_json(out/'training.json',report)
            print('Validation:',name,metrics,'best step:',report['best']['step'],flush=True)
        time.sleep(0.1)
    report['complete'] = True
    save_json(out/'training.json',report)
    del optimizer, adapter, model
    torch.cuda.empty_cache()


def summarize(args):
    data = json.loads((args.out/'dataset.json').read_text())
    val = [x for x in data['items'] if x['split']=='val']
    test = [x for x in data['items'] if x['split']=='test']
    reports = {name:json.loads((args.out/name/'training.json').read_text()) for name in VARIANTS}
    winner = min(reports,key=lambda name:reports[name]['best']['metrics']['selection_score'])
    # Fixed selection on validation; test is evaluated only after choosing the winner.
    models = dict(baseline=SOURCE,**{name:args.out/name/'best.ckpt' for name in VARIANTS})
    results = dict(winner=winner,selection='Lowest validation waveform L1 + 0.2*SFX teacher drift; never test score.',
                   validation={},test={},limitations='Small synthetic test. SFX consistency is distillation, not SFX ground truth. '
                   'Raw waveform SDR, not BSS Eval SDR. No confidence claim from this small pilot.')
    for name,path in models.items():
        model = load_model(path).cuda()
        # The teacher must always use ORIGINAL tail weights, even for a trained tail checkpoint.
        adapter = Adapter(model,tail=name=='tail')
        if name=='tail':
            base = load_model(SOURCE)
            adapter.teacher_tail.load_state_dict(base.tf_model.seqband[adapter.tail_start:].state_dict())
            del base
        results['validation'][name] = evaluate(adapter,val)
        results['test'][name] = evaluate(adapter,test)
        del adapter, model
        torch.cuda.empty_cache()
    save_json(args.out/'results.json',results)
    print(json.dumps(results,indent=2),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage',choices=['prepare','probe','train','summarize','all'],default='all')
    parser.add_argument('--variant',choices=list(VARIANTS)+['all'],default='all')
    parser.add_argument('--out',type=Path,default=PROJECT/'experiments/bandit_pilot_02')
    parser.add_argument('--reviews',type=Path,default=PROJECT/'dataset/ratings.json')
    parser.add_argument('--candidates',type=Path,default=PROJECT/'dataset/speech_candidates')
    parser.add_argument('--music',type=Path,default=PROJECT/'dataset/music_inbox')
    parser.add_argument('--seconds',type=int,default=8,choices=[6,8])
    parser.add_argument('--steps',type=int,default=200)
    parser.add_argument('--accumulation',type=int,default=2)
    parser.add_argument('--lr',type=float,default=5e-5)
    parser.add_argument('--tail-lr',type=float,default=1e-5)
    parser.add_argument('--seed',type=int,default=2027)
    args = parser.parse_args()
    if min(args.steps,args.accumulation)<1:
        parser.error('steps and accumulation must be positive')
    args.out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark = False
    if args.stage in ('all','prepare'):
        prepare(args)
    if args.stage=='probe':
        run_variant(args,'tail',steps=1,output=args.out/'probe')
    if args.stage in ('all','train'):
        for name in VARIANTS if args.variant=='all' else [args.variant]:
            run_variant(args,name)
    if args.stage in ('all','summarize'):
        summarize(args)


if __name__=='__main__':
    main()
