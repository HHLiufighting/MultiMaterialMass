# MultiMaterialMass

**Multi-material-aware Object Mass Estimation** from images, descriptions, and geometry, with 33 material priors.

![Pipeline](assets/pipeline.png)

[Pipeline PDF](assets/pipeline.pdf)

## Demo

Python 3.9+ is required. The mass model is included as `checkpoints/model.npz`.

```bash
python -m pip install -r requirements-images.txt
python demo.py --input examples/frying_pan/input.json
```

The default example is the frying pan in **Figure 7(e)** of the paper: recorded mass **1.111 kg**, predicted mass **1.127 kg** (about **1.41%** relative error).

This reads the original image, four 3D renders, English descriptions, measured dimensions, and mesh occupancy from the example folder, then prints the predicted mass in **kg**. CLIP ViT-B/32 is downloaded on first use (about 600 MB); later runs reuse the local cache. To use an existing local encoder, add `--clip-model /path/to/clip-vit-base-patch32 --local-files-only`.

For a quick offline demo using the included features:

```bash
python -m pip install -r requirements.txt
python demo.py --cached
```

## Examples and custom inputs

These four examples are selected low-error cases from Figure 7 of the paper.

| Frying pan, Fig. 7(e) | Plastic cup, Fig. 7(b) | Leather wallet, Fig. 7(d) | Ceramic baking dish, Fig. 7(f) |
|:---:|:---:|:---:|:---:|
| ![Pan](examples/frying_pan/image.webp) | ![Cup](examples/plastic_cup/image.webp) | ![Wallet](examples/leather_wallet/image.webp) | ![Dish](examples/ceramic_baking_dish/image.webp) |
| [Inputs](examples/frying_pan/input.json) | [Inputs](examples/plastic_cup/input.json) | [Inputs](examples/leather_wallet/input.json) | [Inputs](examples/ceramic_baking_dish/input.json) |

Each folder contains `image.webp`, `render_01.png` through `render_04.png`, and `input.json`. Copy a folder and replace its images and JSON fields to predict a new object. Image paths are relative to the JSON file. Run without `--cached` to encode your inputs:

```bash
python demo.py --input examples/frying_pan/input.json --output results/prediction.json
python demo.py --input examples/*/input.json
```

[Input format](docs/inputs.md). Reconstruction, rendering, and description generation are upstream preparation steps; the demo takes their outputs. Real dimensions and mesh occupancy are needed to establish physical scale.

## Materials and evaluation

All **33 material/component priors**, density intervals, and midpoint densities are provided in the [English table](docs/material_priors.md), [CSV](data/material_priors.csv), and [JSON](data/material_priors.json). Candidate rules are in `materials.py`; void is an additional zero-density state.

The full 1,435-object test feature set is retained for optional evaluation:

```bash
python evaluate.py --all --output-csv results/predictions.csv
python verify_release.py
```

Reference results: ALDE **0.3993**, APE **0.4805**, R²_LS **0.8366**, MNRE **0.7090**, Q **0.8258**. Examples illustrate usage; use the full test set to assess accuracy. See [provenance](docs/provenance.md) and [feature format](docs/feature_schema.md).

Code: [Apache-2.0](LICENSE). Dataset and model attribution: [NOTICE](NOTICE).
