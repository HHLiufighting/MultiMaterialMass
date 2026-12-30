#!/usr/bin/env python3
"""Predict mass from cached features; targets are only loaded for evaluation."""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from model import MaterialMixtureExpDeltaModel

ROOT = Path(__file__).resolve().parent
INPUT_FIELDS = ('images', 'global_text', 'component_text', 'geometry',
                'view_metadata', 'material_features', 'material_densities', 'material_mask')


def load_features(path):
    with np.load(path, allow_pickle=False) as archive:
        data = {k: archive[k] for k in archive.files}
    n = len(data['sample_id'])
    shapes = {'images': (n, 5, 512), 'global_text': (n, 512),
              'component_text': (n, 512), 'geometry': (n, 6),
              'view_metadata': (n, 5, 3), 'material_features': (n, 5, 512),
              'material_densities': (n, 5), 'material_mask': (n, 5),
              'material_names': (n, 5)}
    if n == 0 or len(set(data['sample_id'])) != n:
        raise ValueError('Sample IDs must be nonempty and unique')
    for key, shape in shapes.items():
        if data[key].shape != shape:
            raise ValueError(f'{key}: expected {shape}, got {data[key].shape}')
    for key in INPUT_FIELDS:
        if not np.isfinite(data[key]).all():
            raise ValueError(f'{key}: non-finite input')
    mask = data['material_mask']
    if mask.dtype != np.bool_ or not mask.any(axis=1).all():
        raise ValueError('Every sample needs a boolean mask and at least one material')
    if not (data['material_densities'][mask] > 0).all():
        raise ValueError('Valid materials need positive densities')
    return data


def load_model(device='cpu', checkpoint=ROOT / 'checkpoints/model.npz'):
    config = json.loads((ROOT / 'checkpoints/config.json').read_text())
    model = MaterialMixtureExpDeltaModel(config['feature_dim'], config['max_abs_delta'])
    with np.load(checkpoint, allow_pickle=False) as archive:
        model.load_state_dict({k: torch.from_numpy(archive[k].copy()) for k in archive.files}, strict=True)
    return model.to(device).eval()


@torch.no_grad()
def predict(model, data, indices, device='cpu', batch_size=128):
    if batch_size < 1 or len(indices) == 0:
        raise ValueError('Batch size and number of selected samples must be positive')
    collected = {}
    for start in range(0, len(indices), batch_size):
        selected = indices[start:start + batch_size]
        inputs = [torch.from_numpy(data[k][selected]).to(device) for k in INPUT_FIELDS]
        result = model(*inputs)
        for key, tensor in result.items():
            collected.setdefault(key, []).append(tensor.cpu().numpy())
    return {k: np.concatenate(v) for k, v in collected.items()}


def compute_metrics(prediction, target):
    p, y = np.asarray(prediction, dtype=np.float64), np.asarray(target, dtype=np.float64)
    if p.shape != y.shape or p.ndim != 1 or len(p) == 0:
        raise ValueError('Prediction and target must be nonempty aligned vectors')
    if not (np.isfinite(p).all() and np.isfinite(y).all() and (p > 0).all() and (y > 0).all()):
        raise ValueError('Masses must be finite and positive')
    p, y = np.maximum(p, 1e-8), np.maximum(y, 1e-8)
    lp, ly = np.log(p), np.log(y)
    corr = np.corrcoef(lp, ly)[0, 1] if len(y) > 1 and lp.std() > 0 and ly.std() > 0 else 0.0
    ratio = p / y
    return {'n': len(y), 'alde': float(np.abs(lp - ly).mean()),
            'ape': float((np.abs(p - y) / y).mean()), 'r2_ls': float(corr ** 2),
            'mnre': float(np.minimum(ratio, 1 / ratio).mean()),
            'q': float(((ratio >= 0.5) & (ratio <= 2)).mean())}


def load_targets(path):
    with Path(path).open() as handle:
        rows = list(csv.DictReader(handle))
    targets = {r['sample_id']: float(r['target_kg']) for r in rows}
    if len(rows) != len(targets):
        raise ValueError('Duplicate target IDs')
    return targets


def output_rows(data, indices, output):
    rows = []
    for j, i in enumerate(indices):
        materials = [{'name': str(data['material_names'][i, k]),
                      'density_kg_m3': float(data['material_densities'][i, k]),
                      'latent_volume_fraction': float(output['material_fractions'][j, k])}
                     for k in range(5) if data['material_mask'][i, k]]
        rows.append({'sample_id': str(data['sample_id'][i]),
                     'prediction_kg': float(output['mass'][j]),
                     'physical_mass_kg': float(output['physical_mass'][j]),
                     'mixture_density_kg_m3': float(output['mixture_density'][j]),
                     'void_fraction': float(output['void_fraction'][j]),
                     'delta': float(output['delta'][j]),
                     'correction_factor': float(output['correction_factor'][j]),
                     'materials_json': json.dumps(materials)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    select = parser.add_mutually_exclusive_group()
    select.add_argument('--all', action='store_true', help='Evaluate all bundled samples')
    select.add_argument('--samples', nargs='+', help='Select specific sample IDs')
    parser.add_argument('--features', type=Path, default=ROOT / 'data/test_features.npz')
    parser.add_argument('--targets', type=Path, help='Optional sample_id,target_kg CSV for custom features')
    parser.add_argument('--device', default='cpu', help='cpu (default), cuda, or cuda:N')
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--output-csv', type=Path)
    args = parser.parse_args()
    if args.threads < 1 or args.batch_size < 1:
        parser.error('--threads and --batch-size must be positive')
    torch.set_num_threads(args.threads)
    data = load_features(args.features)
    lookup = {s: i for i, s in enumerate(data['sample_id'])}
    if args.samples:
        missing = set(args.samples) - lookup.keys()
        if missing:
            parser.error('Unknown sample IDs: ' + ', '.join(sorted(missing)))
        indices = np.array([lookup[s] for s in args.samples])
    else:
        indices = np.arange(len(lookup) if args.all else min(4, len(lookup)))
    output = predict(load_model(args.device), data, indices, args.device, args.batch_size)
    rows = output_rows(data, indices, output)
    print('sample_id            predicted_kg  physical_kg     delta  void_fraction')
    for row in rows[:20]:
        print(f"{row['sample_id']:20s} {row['prediction_kg']:12.6f} {row['physical_mass_kg']:12.6f} {row['delta']:9.5f} {row['void_fraction']:13.6f}")
    if len(rows) > 20:
        print(f'... {len(rows)} samples evaluated; use --output-csv to save all outputs.')
    target_path = args.targets
    if target_path is None and args.features.resolve() == (ROOT / 'data/test_features.npz').resolve():
        target_path = ROOT / 'data/test_targets.csv'
    if target_path:
        targets = load_targets(target_path)
        y = [targets[row['sample_id']] for row in rows]
        print(json.dumps(compute_metrics(output['mass'], y), indent=2))
        for row, target in zip(rows, y):
            row['target_kg'] = target
    if args.output_csv:
        args.output_csv.parent.mkdir(parents=True, exist_ok=True)
        with args.output_csv.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f'Saved {args.output_csv}')


if __name__ == '__main__':
    main()
