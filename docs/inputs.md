# Image inputs

Pass one or more JSON files to `python demo.py --input ...`. Each file describes one object. See the complete [frying pan example](../examples/frying_pan/input.json), corresponding to Figure 7(e) of the paper.

| Field | Meaning |
|---|---|
| `sample_id` | An arbitrary object name |
| `image` | Path to the original RGB image |
| `renders` | Exactly four objects with `path` and `yaw_degrees`, in feature order |
| `dimensions_m` | Measured length, width, height in metres |
| `occupancy_ratio` | Mesh volume divided by its rotation-aware bounding-box volume, in (0, 1] |
| `overall_description` | English object description |
| `component_description` | English component description |
| `detailed_component_description` | English part/material details |
| `product_hint` | Optional English category hint for material candidates |

Paths resolve relative to the JSON file. Provide the actual camera yaw for each render. The bundled renders use approximately uniform azimuths of 90, 175.7143, 261.4286, and 364.2857 degrees. Keep this view convention when preparing new inputs. The geometry volume proxy is `length * width * height * occupancy_ratio` in cubic metres. Use the same rotation-aware mesh-box convention for new geometry.

The encoder uses normalized CLIP ViT-B/32 projected features for all five images, the overall description, joined component descriptions, and automatically selected material prompts. Text is truncated to 77 tokens. Descriptions and category hints should describe appearance and composition, without mass labels. Upstream reconstruction, rendering, and description generation are not bundled.

By default, images and text are encoded on every run; no stored mass predictions are used. `--cached` skips only CLIP encoding and still runs the mass network. It verifies the bundled input/image/cache hashes and rejects edited inputs. This mode is intended for the unchanged supplied examples.

`--output results/prediction.json` saves mass, physical mass, effective mixture density, void fraction, correction, and latent material fractions. These fractions are learned from mass supervision, not measured material composition.

An existing encoder can be loaded with `--clip-model /path/to/clip-vit-base-patch32 --local-files-only`. The mass checkpoint requires the original OpenAI CLIP ViT-B/32 encoder; substituting another encoder, even with the same feature dimension, is unsupported.
