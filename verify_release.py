#!/usr/bin/env python3
"""Check integrity, material priors, actual inference, and the five reported metrics."""
import argparse
import csv
import hashlib
import json
import numpy as np
import torch
from evaluate import ROOT, load_features, load_model, predict, compute_metrics, load_targets
from materials import MATERIALS, infer_material_info
from encode_inputs import CLIP_MODEL, InputEncoder, geometry_inputs, load_cached_input, read_input


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--encode-images', action='store_true', help='Also re-encode all four visual examples')
    parser.add_argument('--clip-model', default=CLIP_MODEL)
    parser.add_argument('--local-files-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(4)
    hashes = json.loads((ROOT / 'checksums.json').read_text())
    for name, expected in hashes.items():
        actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        if actual != expected:
            raise AssertionError(f'Checksum mismatch: {name}')
    priors = json.loads((ROOT / 'data/material_priors.json').read_text())
    assert len(priors) == len(MATERIALS) == 33
    for r in priors:
        d = MATERIALS[r['material']]
        assert (r['low_kg_m3'], r['high_kg_m3'], r['kind']) == (d.density_low_kg_m3, d.density_high_kg_m3, d.kind)
        assert r['mid_kg_m3'] == (r['low_kg_m3'] + r['high_kg_m3']) / 2
        assert r['aliases'] == list(d.aliases)
    data = load_features(ROOT / 'data/test_features.npz')
    assert len(data['sample_id']) == 1435
    for i in range(1435):
        for j in np.flatnonzero(data['material_mask'][i]):
            d = MATERIALS[str(data['material_names'][i, j])]
            assert data['material_densities'][i, j] == (d.density_low_kg_m3 + d.density_high_kg_m3) / 2
            assert data['material_density_lows'][i, j] == d.density_low_kg_m3
            assert data['material_density_highs'][i, j] == d.density_high_kg_m3
    # Labels and dimensions cannot change candidate extraction.
    record = {'overall_description': 'plastic box with steel handle'}
    assert infer_material_info(record) == infer_material_info(dict(record, weight_kg=999, length_m=99))
    indices = np.arange(len(data['sample_id']))
    output = predict(load_model(), data, indices)
    fractions = output['material_fractions']
    np.testing.assert_allclose(fractions.sum(1) + output['void_fraction'], 1, atol=2e-7)
    assert np.all(fractions[~data['material_mask']] == 0)
    assert np.all(np.abs(output['delta']) <= 4)
    np.testing.assert_allclose(output['mixture_density'], (fractions * data['material_densities']).sum(1), rtol=2e-6)
    np.testing.assert_allclose(output['mass'], output['physical_mass'] * np.exp(output['delta']), rtol=2e-6)
    with (ROOT / 'data/reference_predictions.csv').open() as handle:
        reference = list(csv.DictReader(handle))
    assert [r['sample_id'] for r in reference] == list(data['sample_id'])
    for key, column in [('mass', 'prediction_kg'), ('physical_mass', 'physical_mass_kg'), ('delta', 'delta')]:
        np.testing.assert_allclose(output[key], [float(r[column]) for r in reference], rtol=1e-4, atol=3e-6)
    targets = load_targets(ROOT / 'data/test_targets.csv')
    metrics = compute_metrics(output['mass'], [targets[s] for s in data['sample_id']])
    expected = json.loads((ROOT / 'data/reference_metrics.json').read_text())
    for key, value in expected.items():
        np.testing.assert_allclose(metrics[key], value, rtol=0, atol=1e-6)
    # Check a different batching pattern, independent of evaluation labels.
    small = predict(load_model(), data, indices[:4], batch_size=1)
    np.testing.assert_allclose(small['mass'], output['mass'][:4], rtol=1e-4, atol=3e-6)
    encoder = InputEncoder(args.clip_model, local_files_only=args.local_files_only) if args.encode_images else None
    model = load_model()
    examples = json.loads((ROOT / 'examples/index.json').read_text())
    for example in examples:
        path = ROOT / 'examples' / example['example'] / 'input.json'
        record, _ = read_input(path)
        cached = load_cached_input(path)
        geometry, views = geometry_inputs(record)
        np.testing.assert_allclose(geometry, cached['geometry'], rtol=0, atol=1e-6)
        np.testing.assert_allclose(views, cached['view_metadata'], rtol=0, atol=1e-7)
        candidates = infer_material_info(record, record.get('product_hint', ''))['candidates']
        assert [c['name'] for c in candidates] == list(cached['material_names'][0, cached['material_mask'][0]])
        index = list(data['sample_id']).index(example['evaluation_id'])
        for key in data:
            if key != 'sample_id':
                np.testing.assert_array_equal(cached[key], data[key][index:index + 1])
        if encoder:
            encoded = encoder.encode(path)
            for key in ('images', 'global_text', 'component_text', 'material_features'):
                # Upstream GPU and fresh CPU CLIP features may differ slightly.
                np.testing.assert_allclose(encoded[key], cached[key], rtol=0, atol=3e-4,
                                           err_msg=f"{example['example']}: {key}")
            fresh = predict(model, encoded, np.array([0]))['mass']
            previous = predict(model, cached, np.array([0]))['mass']
            np.testing.assert_allclose(fresh, previous, rtol=1e-3, atol=1e-5)
            print(f"PASS: image encoding and mass prediction for {example['example']} ({fresh[0]:.6f} kg)")
    print('PASS: checksums, 33 priors, 1435 model predictions, physical identities, five metrics, batching.')
    print('PASS: four example inputs, material candidates, geometry, and feature-cache correspondence.')
    print(json.dumps(metrics, indent=2))


if __name__ == '__main__':
    main()
