#!/usr/bin/env python3
"""Estimate mass from an original image, four renders, descriptions, and geometry."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from encode_inputs import CLIP_MODEL, InputEncoder, load_cached_input, read_input
from evaluate import ROOT, load_model, output_rows, predict


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, nargs='+',
                        default=[ROOT / 'examples/frying_pan/input.json'],
                        help='One or more input JSON files; image paths are relative to each JSON')
    parser.add_argument('--cached', action='store_true', help='Use verified bundled CLIP features offline')
    parser.add_argument('--clip-model', default=CLIP_MODEL, help='CLIP model ID or local ViT-B/32 directory')
    parser.add_argument('--local-files-only', action='store_true', help='Disable CLIP downloads')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--output', type=Path, help='Save predictions and material fractions as JSON')
    args = parser.parse_args()
    if args.threads < 1:
        parser.error('--threads must be positive')
    torch.set_num_threads(args.threads)
    try:
        for path in args.input:
            read_input(path)
        encoder = None if args.cached else InputEncoder(args.clip_model, args.device, args.local_files_only)
        model = load_model(args.device)
        rows = []
        for path in args.input:
            data = load_cached_input(path) if args.cached else encoder.encode(path)
            output = predict(model, data, np.array([0]), args.device)
            row = output_rows(data, [0], output)[0]
            row['materials'] = json.loads(row.pop('materials_json'))
            rows.append(row)
            print(f"{row['sample_id']}: {row['prediction_kg']:.6f} kg")
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(rows, indent=2) + '\n', encoding='utf-8')
            print(f'Saved {args.output}')
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        parser.exit(1, f'Error: {exc}\n')


if __name__ == '__main__':
    main()
