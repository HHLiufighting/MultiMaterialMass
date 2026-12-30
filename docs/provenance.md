# Provenance

The mass network and all 33 material definitions reproduce the author's multi-material experiment. The checkpoint is selected by validation absolute log error, without using test performance. Training used AdamW, batch size 128, learning rate 0.0002, weight decay 0.0001, seed 1, and a 100-epoch budget; the selected epoch is 38. The correction bound is 4, regularization weight 0.01, and warmup 10 epochs. These training settings are provenance, not requirements for inference.

The source split contains 141,950 training, 6,529 validation, and 1,435 test objects from the Image2Mass Amazon product dataset. Only test features, separate evaluation labels, and four visual examples are included. Release sample IDs are sequential; `examples/index.json` maps the named examples to these evaluation IDs and their paper panels. The examples are four of the eight low-error cases in Figure 7: the frying pan (e), plastic cup (b), leather wallet (d), and ceramic baking dish (f). They are selected successes, not an estimate of overall accuracy. Use the complete test set for evaluation.

Example images and descriptions are copied from the original experiment. Renders match the four views used by this checkpoint, and geometry matches the released test cache. The volume proxy is reconstructed mesh occupancy under a rotation-aware box, scaled by measured dimensions. Original cached features are float32 exports. Re-encoding with CLIP may introduce small numerical differences across software versions and devices.

`checkpoints/model.npz` contains only network tensors. `data/test_features.npz` contains model inputs, with labels and reference predictions in separate files. No pickle loading is required. The package includes neither CLIP weights nor upstream reconstruction/description models. Raw-input inference uses the published OpenAI CLIP ViT-B/32 encoder.

Density intervals are fixed engineering priors, not measured per-object values or statistical confidence intervals. Printed circuit board and battery cell are component proxies.

## Verification

`verify_release.py` checks file integrity, all 33 priors, candidate generation, example/cache correspondence, actual mass inference against original reference predictions, mixture identities, and all five test metrics. Add `--encode-images --local-files-only` to check all four examples by re-encoding their images and text with a locally cached CLIP encoder.

The original CPU reference used Python 3.9.12, PyTorch 1.12.0, and NumPy 1.26.1. APE is a ratio. R²_LS is squared Pearson correlation of log masses; Q is the fraction of predicted/recorded mass ratios in [0.5, 2]. The exact metric values are in `data/reference_metrics.json`.
