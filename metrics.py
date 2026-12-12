"""Portable evaluation of saved 8-bit PNGs using the verified user protocol.

The training model receives RGB. PSNR/SSIM decode each saved prediction and
canonical GT as OpenCV BGR FP32 / 255; PCQI separately decodes integer gray
with GT as reference. LPIPS Alex/v0.1 uses RGB decoded from those same PNGs.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import tempfile
import threading
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
import scipy
from scipy.signal import correlate2d
import torch
from torch.nn import functional as F
import torchmetrics
from torchmetrics.image import StructuralSimilarityIndexMeasure

LOCAL_HUB = Path(__file__).resolve().parent / 'assets' / 'torch_hub'
_HUB_LOCK = threading.RLock()


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def json_safe(value):
    """Preserve perfect-image PSNR without emitting invalid JSON Infinity."""
    if isinstance(value, float):
        if math.isnan(value):
            raise ValueError('NaN is not a valid metric result')
        if math.isinf(value):
            return 'Infinity' if value > 0 else '-Infinity'
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_safe(item) for item in value]
    return value


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(json_safe(value), ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def metric_protocol(device='cpu', lpips=True):
    return {
        'device': str(device),
        'prediction_domain': 'saved 8-bit PNG: round(clamp(raw RGB,0,1)*255); metrics are not computed on raw floats',
        'color_decode': 'cv2.imread(IMREAD_COLOR): BGR uint8 -> permuted FP32 NCHW /255',
        'psnr': 'per-image FP32 F.mse_loss; clamp both [0,1]; 10*log10(1/mse), no epsilon',
        'ssim': 'fresh torchmetrics StructuralSimilarityIndexMeasure(data_range=1) per image; all other parameters default; reset after each pair',
        'pcqi': 'GT reference; cv2.imread(path,0).astype(float64), integer-gray 0..255; normalized cv2 Gaussian11 sigma1.5; scipy correlate2d valid; C3,L256; separate sqrt(var1)*sqrt(var2); no output clamp',
        'lpips': 'pyiqa LPIPS Alex/v0.1 original formula; RGB decoded from the same saved PNG/GT' if lpips else 'explicitly disabled by caller; reported as null',
        'aggregation': 'arithmetic mean of every manifest row, in explicit manifest order; no skipping/subsampling',
        'json_infinity': 'exact infinite PSNR is represented as the JSON string Infinity; Python return value is float inf',
        'versions': {'torch': torch.__version__, 'torchmetrics': torchmetrics.__version__, 'opencv': cv2.__version__, 'scipy': scipy.__version__, 'numpy': np.__version__},
        'metric_source_sha256': file_sha256(__file__),
    }


def _validate_tensor_pair(prediction, target):
    if prediction.ndim != 4 or prediction.shape != target.shape or prediction.shape[:2] != (1, 3):
        raise ValueError('Expected matching single-image BGR tensors shaped 1x3xHxW')
    if prediction.device != target.device:
        raise ValueError('Prediction and GT must be on the same device')
    prediction, target = prediction.float().clamp(0, 1), target.float().clamp(0, 1)
    if not bool(torch.isfinite(prediction).all()) or not bool(torch.isfinite(target).all()):
        raise ValueError('Nonfinite metric input')
    return prediction, target


@torch.no_grad()
def psnr_tensor(prediction, target):
    with torch.autocast(device_type=prediction.device.type, enabled=False):
        prediction, target = _validate_tensor_pair(prediction, target)
        return float((10 * torch.log10(1.0 / F.mse_loss(prediction, target))).cpu())


@torch.no_grad()
def ssim_tensor(prediction, target):
    with torch.autocast(device_type=prediction.device.type, enabled=False):
        prediction, target = _validate_tensor_pair(prediction, target)
        metric = StructuralSimilarityIndexMeasure(data_range=1).to(prediction.device)
        try:
            value = float(metric(prediction, target).cpu())
        finally:
            metric.reset()
    if not math.isfinite(value):
        raise ValueError('Nonfinite SSIM')
    return value


def pcqi_gray(img1_gt, img2_prediction):
    """Literal validated user PCQI formula; the first argument is always GT."""
    img1, img2 = np.asarray(img1_gt, dtype=float), np.asarray(img2_prediction, dtype=float)
    if img1.ndim != 2 or img1.shape != img2.shape or min(img1.shape) < 11:
        raise ValueError('PCQI requires matching grayscale dimensions >=11')
    if not np.isfinite(img1).all() or not np.isfinite(img2).all():
        raise ValueError('Nonfinite PCQI input')
    window = np.multiply(cv2.getGaussianKernel(11, 1.5), cv2.getGaussianKernel(11, 1.5).T)
    window = window / window.sum()
    mu1 = correlate2d(img1, window, mode='valid')
    mu2 = correlate2d(img2, window, mode='valid')
    sigma1_sq = correlate2d(img1 * img1, window, mode='valid') - mu1 * mu1
    sigma2_sq = correlate2d(img2 * img2, window, mode='valid') - mu2 * mu2
    sigma12 = correlate2d(img1 * img2, window, mode='valid') - mu1 * mu2
    sigma1_sq = np.maximum(0, sigma1_sq)
    sigma2_sq = np.maximum(0, sigma2_sq)
    contrast = (4 / np.pi) * np.arctan((sigma12 + 3) / (sigma1_sq + 3))
    structure = (sigma12 + 3) / (np.sqrt(sigma1_sq) * np.sqrt(sigma2_sq) + 3)
    intensity = np.exp(-np.abs(mu1 - mu2) / 256)
    result = float((contrast * structure * intensity).mean())
    if not math.isfinite(result):
        raise ValueError('Nonfinite PCQI')
    return result


def assert_prediction_png8(path):
    path = Path(path)
    with path.open('rb') as handle:
        header = handle.read(26)
    if path.suffix.lower() != '.png' or len(header) < 26 or header[:8] != b'\x89PNG\r\n\x1a\n' or header[12:16] != b'IHDR' or header[24] != 8:
        raise ValueError(f'Prediction is not an 8-bit PNG: {path}')


def read_bgr_tensor(path, device='cpu'):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f'Cannot decode color image; no rows may be skipped: {path}')
    return (torch.from_numpy(image).permute(2, 0, 1).unsqueeze(0).float() / 255.0).to(device)


def read_gray_float(path):
    image = cv2.imread(str(path), 0)
    if image is None:
        raise ValueError(f'Cannot decode integer-gray image: {path}')
    return image.astype(float)


def score_pair(prediction_png, gt_path, device='cpu', lpips_metric=None):
    assert_prediction_png8(prediction_png)
    prediction, target = read_bgr_tensor(prediction_png, device), read_bgr_tensor(gt_path, device)
    if prediction.shape != target.shape:
        raise ValueError(f'Prediction/GT sizes differ: {prediction_png} / {gt_path}')
    scores = {'psnr': psnr_tensor(prediction, target), 'ssim': ssim_tensor(prediction, target),
              'pcqi': pcqi_gray(read_gray_float(gt_path), read_gray_float(prediction_png)), 'lpips': None}
    if lpips_metric is not None:
        with torch.inference_mode(), torch.autocast(device_type=prediction.device.type, enabled=False):
            value = lpips_metric(prediction[:, [2, 1, 0]], target[:, [2, 1, 0]])
            if value.numel() != 1:
                raise ValueError('LPIPS must return exactly one score per image')
            scores['lpips'] = float(value.cpu())
        if not math.isfinite(scores['lpips']):
            raise ValueError('Nonfinite LPIPS; metric cannot silently be omitted')
    return scores


def save_prediction_png(rgb_chw, path):
    if rgb_chw.ndim != 3 or rgb_chw.shape[0] != 3 or not bool(torch.isfinite(rgb_chw).all()):
        raise ValueError('Prediction must be finite RGB CHW')
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    pixels = (rgb_chw.float().clamp(0, 1) * 255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy()
    Image.fromarray(pixels, 'RGB').save(path, format='PNG')
    assert_prediction_png8(path)
    return path


def _local_lpips(device, head_weights=None):
    """Use existing local/cache weights; never silently substitute random nets."""
    import pyiqa
    # Portable project assets take priority. Existing cache is a deliberate
    # fallback only for an installation where packaged assets are absent.
    hub = LOCAL_HUB if LOCAL_HUB.is_dir() else Path(torch.hub.get_dir())
    alex = hub / 'checkpoints' / 'alexnet-owt-7be5be79.pth'
    head = Path(head_weights).expanduser().resolve() if head_weights else hub / 'pyiqa' / 'LPIPS_v0.1_alex-df73285e.pth'
    if not alex.is_file() or not head.is_file():
        raise FileNotFoundError('LPIPS requires existing AlexNet and Alex/v0.1 LPIPS weights. Missing: ' + ', '.join(str(path) for path in (alex, head) if not path.is_file()) + '. Install/cache the pretrained files explicitly; this evaluator does not omit LPIPS or download implicitly.')
    with _HUB_LOCK:
        prior_hub = torch.hub.get_dir()
        torch.hub.set_dir(str(hub))
        try:
            metric = pyiqa.create_metric('lpips', device='cpu', as_loss=False, check_input_range=False,
                net='alex', version='0.1', pretrained=True, pretrained_model_path=str(head),
                lpips=True, pnet_rand=False, pnet_tune=False, spatial=False, eval_mode=True)
        finally:
            torch.hub.set_dir(prior_hub)
    metric = metric.to(device).eval().requires_grad_(False)
    return metric, {'hub': str(hub.resolve()), 'packaged_assets': hub == LOCAL_HUB,
                    'alexnet': str(alex.resolve()), 'alexnet_sha256': file_sha256(alex),
                    'lpips': str(head.resolve()), 'lpips_sha256': file_sha256(head), 'pyiqa_version': pyiqa.__version__}


def manifest_rows(dataset):
    """Resolve explicit dataset rows, including Subset, without approximating GT."""
    if isinstance(dataset, torch.utils.data.Subset):
        base = manifest_rows(dataset.dataset)
        return [base[int(index)] for index in dataset.indices]
    if bool(getattr(dataset, 'augment', False)):
        raise ValueError('Validation augmentation must be disabled when scoring canonical GT files')
    rows = getattr(dataset, 'rows', None)
    if rows is None:
        rows = getattr(dataset, 'records', None)
    if rows is None or len(rows) != len(dataset):
        raise ValueError('Evaluation dataset must expose one canonical rows/records dict per sample')
    result=[]; names=set(); targets=set()
    for row in rows:
        if not isinstance(row, dict) or not row.get('input') or not row.get('target'):
            raise ValueError('Each evaluation row requires explicit input and target paths')
        x, y = Path(row['input']).expanduser(), Path(row['target']).expanduser()
        if not x.is_absolute() or not y.is_absolute():
            raise ValueError('Dataset rows must contain canonical absolute paths')
        x,y=x.resolve(),y.resolve();name=str(row.get('name') or x.name)
        if not name or name in names or y in targets:
            raise ValueError('Duplicate/empty evaluation name or canonical GT path')
        if not x.is_file() or not y.is_file():
            raise FileNotFoundError(f'Evaluation pair missing: {x} / {y}')
        names.add(name);targets.add(y);result.append({**row,'name':name,'input':str(x),'target':str(y)})
    return result


def _contact_sheet(rows, path):
    if not rows:
        return None
    tiles=[]
    for row in rows:
        images=[]
        for key in ('input','prediction','target'):
            with Image.open(row[key]) as image:
                images.append(image.convert('RGB').copy())
        size=images[0].size
        if any(image.size != size for image in images):
            raise ValueError('Preview input/prediction/GT shapes differ; no preview resizing')
        tile=Image.new('RGB',(size[0]*3,size[1]+24),(8,17,30));draw=ImageDraw.Draw(tile)
        for column,(label,image) in enumerate(zip(('Input','Prediction','GT'),images)):
            tile.paste(image,(column*size[0],24));draw.text((column*size[0]+6,5),label,fill=(235,243,250))
        tiles.append(tile)
    if len({tile.size for tile in tiles})!=1:
        raise ValueError('Fixed preview rows must have equal dimensions')
    sheet=Image.new('RGB',(tiles[0].width, sum(tile.height for tile in tiles)),(8,17,30))
    offset=0
    for tile in tiles:sheet.paste(tile,(0,offset));offset+=tile.height
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);sheet.save(path);return str(path.resolve())


class Evaluator:
    def __init__(self, device='cpu', lpips=True, lpips_weights=None):
        self.device=torch.device(device);self.lpips_enabled=bool(lpips);self.lpips_metric=None;self.weight_provenance=None
        if self.lpips_enabled:
            self.lpips_metric,self.weight_provenance=_local_lpips(self.device,lpips_weights)

    def evaluate(self, model, loader, output_dir, save_images=True, preview_count=8):
        if not isinstance(preview_count,int) or preview_count<0:
            raise ValueError('preview_count must be a nonnegative integer')
        pairs=manifest_rows(loader.dataset)
        if not pairs:raise ValueError('Empty validation dataset')
        output=Path(output_dir).expanduser().resolve();output.mkdir(parents=True,exist_ok=True)
        result_path=output/'result.json'
        if result_path.exists():raise FileExistsError(f'Use a fresh evaluation directory: {output}')
        temporary=None
        if save_images:
            predictions=output/'predictions';predictions.mkdir(parents=True,exist_ok=True)
            if any(predictions.iterdir()):raise FileExistsError('Prediction directory must be empty')
        else:
            temporary=tempfile.TemporaryDirectory(prefix='metric_png_',dir=output);predictions=Path(temporary.name)
        preview_dir=output/'previews';preview_dir.mkdir(parents=True,exist_ok=True)
        rows=[];preview_rows=[];was_training=model.training
        model.eval()
        try:
            with torch.inference_mode():
                for batch in loader:
                    if not isinstance(batch,(tuple,list)) or len(batch)!=3:
                        raise ValueError('Evaluation batch must be (input, target, names)')
                    x,y,names=batch
                    if not isinstance(x,torch.Tensor) or not isinstance(y,torch.Tensor) or x.ndim!=4 or x.shape!=y.shape or x.shape[1]!=3:
                        raise ValueError('Loader input/target must be equal RGB NCHW tensors')
                    names=[names] if isinstance(names,str) else list(names)
                    if len(names)!=len(x):raise ValueError('Batch names count differs from batch images')
                    x=x.to(self.device,non_blocking=True)
                    with torch.autocast(device_type=self.device.type,enabled=False):prediction=model(x.float())
                    if not isinstance(prediction,torch.Tensor) or prediction.shape!=x.shape:
                        raise ValueError('Model must return an RGB NCHW tensor matching input size')
                    for image,name in zip(prediction,names):
                        index=len(rows)
                        if index>=len(pairs) or str(name)!=pairs[index]['name']:
                            raise ValueError('Loader order/count differs from manifest; require complete shuffle=False evaluation')
                        pair=pairs[index];path=predictions/f'{index:03d}_{Path(pair["name"]).stem}.png'
                        save_prediction_png(image,path)
                        scores=score_pair(path,pair['target'],self.device,self.lpips_metric)
                        row={'index':index,'name':pair['name'],'input':pair['input'],'target':pair['target'],'prediction':str(path.resolve()),
                             'prediction_retained':bool(save_images),'prediction_sha256':file_sha256(path),'target_sha256':file_sha256(pair['target']),**scores}
                        if index<preview_count:
                            preview_path=preview_dir/path.name
                            preview_path.write_bytes(path.read_bytes())
                            preview_rows.append({**row,'prediction':str(preview_path.resolve())})
                        rows.append(row)
            if len(rows)!=len(pairs):
                raise ValueError(f'Incomplete evaluation: expected all {len(pairs)} rows; scored {len(rows)}')
            csv_path=output/'per_image.csv'
            with csv_path.open('w',newline='',encoding='utf-8') as handle:
                writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
            preview_path=_contact_sheet(preview_rows,preview_dir/'contact_sheet.png')
            result={'passed':True,'images':len(rows),'sample_names':[row['name'] for row in rows],
                    **{key:math.fsum(row[key] for row in rows)/len(rows) if key!='lpips' or self.lpips_enabled else None for key in ('psnr','ssim','lpips','pcqi')},
                    'per_image_csv':str(csv_path.resolve()),'prediction_dir':str(predictions.resolve()) if save_images else None,
                    'preview_dir':str(preview_dir.resolve()),'preview_path':preview_path,'preview_count':len(preview_rows),
                    'prediction_retained_count':len(rows) if save_images else 0,'protocol':metric_protocol(self.device,self.lpips_enabled),
                    'lpips_weight_provenance':self.weight_provenance,'metric_result_json':str(result_path.resolve())}
            atomic_json(result_path,result)
            return result
        finally:
            model.train(was_training)
            if temporary is not None:temporary.cleanup()
