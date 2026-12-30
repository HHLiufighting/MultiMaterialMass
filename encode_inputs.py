"""Prepare mass-model inputs from RGB images, descriptions, and geometry."""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from materials import infer_material_info

CLIP_MODEL = 'openai/clip-vit-base-patch32'


def read_input(path):
    path = Path(path).resolve()
    record = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(record.get('sample_id'), str) or not record['sample_id'].strip():
        raise ValueError('sample_id must be a nonempty string')
    if not isinstance(record.get('overall_description'), str) or not record['overall_description'].strip():
        raise ValueError('overall_description must be a nonempty English description')
    for key in ('component_description', 'detailed_component_description', 'product_hint'):
        if not isinstance(record.get(key, ''), str):
            raise ValueError(f'{key} must be a string')
    dims = np.asarray(record['dimensions_m'], dtype=np.float64)
    if dims.shape != (3,) or not np.isfinite(dims).all() or (dims <= 0).any():
        raise ValueError('dimensions_m must contain three finite positive lengths in metres')
    q = float(record['occupancy_ratio'])
    if not math.isfinite(q) or not 0 < q <= 1:
        raise ValueError('occupancy_ratio must be in (0, 1]')
    renders = record['renders']
    if not isinstance(renders, list) or len(renders) != 4:
        raise ValueError('Exactly four rendered views are required')
    for view in renders:
        if not math.isfinite(float(view['yaw_degrees'])):
            raise ValueError('Render yaw angles must be finite degrees')
    paths = [path.parent / record['image']] + [path.parent / v['path'] for v in renders]
    for image in paths:
        if not image.is_file():
            raise FileNotFoundError(f'Input image not found: {image}')
    if len({p.resolve() for p in paths}) != 5:
        raise ValueError('Provide one original image and four distinct rendered-view files')
    return record, paths


def geometry_inputs(record):
    length, width, height = [max(float(x), 1e-8) for x in record['dimensions_m']]
    bbox = max(length * width * height, 1e-12)
    q = float(record['occupancy_ratio'])
    volume = max(float(np.prod(record['dimensions_m'])) * q, 1e-12)
    geometry = [math.log(length), math.log(width), math.log(height),
                math.log(bbox), math.log(volume), q]
    views = [[0.0, 0.0, 1.0]]
    for view in record['renders']:
        yaw = math.radians(float(view['yaw_degrees']))
        views.append([1.0, math.sin(yaw), math.cos(yaw)])
    return np.asarray([geometry], dtype=np.float32), np.asarray([views], dtype=np.float32)


def load_cached_input(path):
    """Use bundled features only when all source files are unchanged."""
    from evaluate import load_features

    path = Path(path).resolve()
    record, images = read_input(path)
    manifest = json.loads((path.parent / 'cache.json').read_text(encoding='utf-8'))
    required = [path, *images, path.parent / 'features.npz']
    for item in required:
        relative = item.relative_to(path.parent).as_posix()
        expected = manifest['sha256'].get(relative)
        if expected != hashlib.sha256(item.read_bytes()).hexdigest():
            raise ValueError(f'Cached input changed: {relative}. Run without --cached to re-encode.')
    data = load_features(path.parent / 'features.npz')
    if list(data['sample_id']) != [record['sample_id']]:
        raise ValueError('Cached sample ID does not match input.json')
    return data


class InputEncoder:
    def __init__(self, model=CLIP_MODEL, device='cpu', local_files_only=False):
        try:
            from transformers import CLIPModel, CLIPProcessor
        except ImportError as exc:
            raise RuntimeError('Install image dependencies: pip install -r requirements-images.txt') from exc
        self.device = device
        self.processor = CLIPProcessor.from_pretrained(model, local_files_only=local_files_only)
        self.model = CLIPModel.from_pretrained(model, local_files_only=local_files_only).to(device).eval()
        if self.model.config.projection_dim != 512:
            raise ValueError('The mass checkpoint requires CLIP ViT-B/32 with 512-dimensional features')

    @torch.no_grad()
    def encode(self, path):
        from PIL import Image

        record, paths = read_input(path)
        images = []
        for path in paths:
            with Image.open(path) as image:
                images.append(image.convert('RGB'))
        candidates = infer_material_info(record, record.get('product_hint', ''))['candidates']
        component = ' '.join(record.get(k, '') for k in
                             ('component_description', 'detailed_component_description')).strip()
        texts = [record['overall_description'], component]
        texts.extend(f"a material made of {c['name']}" for c in candidates)
        image_inputs = self.processor(images=images, return_tensors='pt')
        text_inputs = self.processor(text=texts, padding=True, truncation=True,
                                     max_length=77, return_tensors='pt')
        image_features = self.model.get_image_features(**{k: v.to(self.device) for k, v in image_inputs.items()})
        text_features = self.model.get_text_features(**{k: v.to(self.device) for k, v in text_inputs.items()})
        image_features = torch.nn.functional.normalize(image_features.float(), dim=-1).cpu().numpy()
        text_features = torch.nn.functional.normalize(text_features.float(), dim=-1).cpu().numpy()
        count = len(candidates)
        material_features = np.zeros((1, 5, 512), dtype=np.float32)
        material_features[0, :count] = text_features[2:]
        densities = np.zeros((1, 5), dtype=np.float32)
        lows, highs = densities.copy(), densities.copy()
        mask = np.zeros((1, 5), dtype=bool)
        names = np.full((1, 5), '', dtype='<U32')
        for i, candidate in enumerate(candidates):
            names[0, i] = candidate['name']
            densities[0, i] = candidate['density_mid_kg_m3']
            lows[0, i] = candidate['density_low_kg_m3']
            highs[0, i] = candidate['density_high_kg_m3']
            mask[0, i] = True
        geometry, views = geometry_inputs(record)
        return dict(sample_id=np.array([record['sample_id']]), images=image_features[None],
                    global_text=text_features[0:1], component_text=text_features[1:2],
                    geometry=geometry, view_metadata=views, material_features=material_features,
                    material_densities=densities, material_density_lows=lows,
                    material_density_highs=highs, material_mask=mask, material_names=names)
