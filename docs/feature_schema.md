# Cached feature interface

`--features` accepts a NumPy `.npz` with no object arrays. N is the number of objects. Use float32 for numeric inputs, bool for masks, and Unicode arrays for IDs/names. The model uses five images and at most five materials.

| Key | Shape | Definition |
|---|---|---|
| sample_id | N | Unique IDs |
| images | N × 5 × 512 | CLIP image features: original then four renders |
| global_text | N × 512 | CLIP overall-description feature |
| component_text | N × 512 | CLIP joined component + detailed-component description |
| geometry | N × 6 | [log L, log W, log H, log(LWH), log V, q] |
| view_metadata | N × 5 × 3 | Original [0,0,1]; render [1,sin(yaw),cos(yaw)] |
| material_features | N × 5 × 512 | CLIP material text features; zero padding |
| material_densities | N × 5 | Midpoint density in kg/m³; zero padding |
| material_mask | N × 5 | True for valid material slots |
| material_names | N × 5 | Material names; empty string for padding |
| material_density_lows | N × 5 | Optional descriptive density lower bounds |
| material_density_highs | N × 5 | Optional descriptive density upper bounds |

All CLIP vectors use `openai/clip-vit-base-patch32` projected features, normalized to unit L2 length before caching. Material prompt: `a material made of {name}`. Overall text uses the overall description without dimensions; component text joins the component and detailed-component descriptions with one space. Text is tokenized with truncation to the encoder's maximum length. Do not supply weight-bearing filenames as descriptions.

Lengths are in metres; V is in m³. The geometry calculation clamps L/W/H to at least 1e-8, and LWH and V to at least 1e-12 before taking natural logs. These logs implicitly use reference scales 1 m and 1 m³. `q` is the mesh/bounding-box occupancy ratio; V = q LWH before numerical clamps. Angles in sin/cos are radians converted from stored yaw degrees. For the released cache the render indices are [0,5,10,16], with yaw angles approximately [90,175.7143,261.4286,364.2857] degrees. They represent four approximately orthogonal azimuths, not exactly 90-degree intervals.

For optional evaluation, a separate CSV must contain `sample_id,target_kg`. Every selected sample needs a positive target. Targets are never arguments to `model.forward`.

The model returns `mass`, `corrected_mass`, `physical_mass`, `delta`, `correction_factor`, `mixture_density`, `material_fractions`, `void_fraction`, `view_weights`, and `text_weights`. The physical quantity named `mixture_density` is an effective density relative to the geometric volume proxy.
