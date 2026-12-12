"""Evaluate one local TRLC checkpoint on every validation manifest row."""
from __future__ import annotations

import argparse
from datetime import datetime
from collections.abc import Mapping
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from config import ROOT, load_config, resolve_path
from data import PairedImageDataset
from models import TRLCModel
from metrics import Evaluator, atomic_json, file_sha256, json_safe


def extract_model_state(checkpoint):
    if not isinstance(checkpoint, Mapping):
        raise ValueError('Checkpoint must be a model state dict or checkpoint mapping')
    state=None
    for key in ('model','state_dict','model_state_dict'):
        if isinstance(checkpoint.get(key), Mapping):state=checkpoint[key];break
    if state is None:state=checkpoint
    if not state or not all(isinstance(key,str) and isinstance(value,torch.Tensor) for key,value in state.items()):
        raise ValueError('Checkpoint has no valid nonempty model tensor state dictionary')
    if all(key.startswith('module.') for key in state):state={key[len('module.'):]:value for key,value in state.items()}
    return state


def checkpoint_epoch(checkpoint):
    """Actual stored model epoch, never best_epoch for an arbitrary last.pt."""
    if not isinstance(checkpoint,Mapping):return None
    for key in ('epoch','completed_epochs'):
        value=checkpoint.get(key)
        if isinstance(value,int) and not isinstance(value,bool) and value>=0:return value
    value=checkpoint.get('next_epoch')
    return max(0,value-1) if isinstance(value,int) and not isinstance(value,bool) else None


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default='configs/default.json')
    parser.add_argument('--checkpoint','--weights',dest='checkpoint',required=True)
    parser.add_argument('--output',help='Fresh output directory; defaults under the configured run')
    parser.add_argument('--device',help='Default: training.device from the local config')
    parser.add_argument('--batch-size',type=int,help='Default: data.validation_batch_size')
    parser.add_argument('--workers',type=int,help='Default: data.workers')
    parser.add_argument('--cpu-threads',type=int)
    parser.add_argument('--no-lpips',action='store_true',help='Explicitly disable LPIPS; its result will be null, never silently omitted')
    parser.add_argument('--lpips-weights',help='Existing local Alex/v0.1 LPIPS head weights; AlexNet must also be cached')
    parser.add_argument('--no-save-images',action='store_true',help='Compute from temporary saved PNGs; retain previews and CSV only')
    args=parser.parse_args(argv)
    cfg=load_config(args.config)
    device=torch.device(args.device or cfg['training']['device'])
    threads=args.cpu_threads if args.cpu_threads is not None else cfg['training'].get('cpu_threads',4)
    batch=args.batch_size if args.batch_size is not None else cfg['data']['validation_batch_size']
    workers=args.workers if args.workers is not None else cfg['data']['workers']
    if threads<=0 or batch<=0 or workers<0:parser.error('threads/batch must be positive; workers must be nonnegative')
    torch.set_num_threads(threads)
    torch.manual_seed(cfg['seed'])
    if device.type=='cuda':
        if not torch.cuda.is_available():raise RuntimeError('CUDA was requested but is unavailable; select --device cpu explicitly')
        torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    path=resolve_path(args.checkpoint).resolve()
    # Trusted training checkpoints also contain optimizer and NumPy RNG state.
    checkpoint=torch.load(path,map_location='cpu',weights_only=False)
    stored_cfg=checkpoint.get('config') if isinstance(checkpoint,Mapping) else None
    if isinstance(stored_cfg,Mapping) and isinstance(stored_cfg.get('model'),Mapping) and dict(stored_cfg['model'])!=cfg['model']:
        raise ValueError('Checkpoint model configuration differs from --config; choose the matching ablation/architecture')
    model=TRLCModel(**cfg['model']);model.load_state_dict(extract_model_state(checkpoint),strict=True);model.to(device)
    dataset=PairedImageDataset(resolve_path(cfg['data']['val']),project_root=ROOT,crop_size=None,augment=False)
    loader=DataLoader(dataset,batch_size=batch,shuffle=False,drop_last=False,num_workers=workers,pin_memory=device.type=='cuda')
    output=resolve_path(args.output).resolve() if args.output else resolve_path(cfg['training']['output'])/'evaluations'/f'{path.stem}_{datetime.now().strftime("%Y%m%d_%H%M%S_%f")}'
    evaluator=Evaluator(device=device,lpips=not args.no_lpips,lpips_weights=args.lpips_weights)
    result=evaluator.evaluate(model,loader,output,save_images=not args.no_save_images,preview_count=cfg['training'].get('preview_samples',8))
    result.update(checkpoint=str(path),checkpoint_sha256=file_sha256(path),checkpoint_epoch=checkpoint_epoch(checkpoint),
                  config=cfg,config_path=str(resolve_path(args.config).resolve()),config_sha256=file_sha256(resolve_path(args.config)),
                  validation_manifest=str(resolve_path(cfg['data']['val']).resolve()),validation_manifest_sha256=file_sha256(resolve_path(cfg['data']['val'])))
    atomic_json(output/'result.json',result)
    import json
    print(json.dumps(json_safe({key:result[key] for key in ('images','psnr','ssim','lpips','pcqi','per_image_csv','prediction_dir','preview_path','checkpoint_epoch')}),ensure_ascii=False,indent=2,allow_nan=False))
    return result


if __name__=='__main__':main()
