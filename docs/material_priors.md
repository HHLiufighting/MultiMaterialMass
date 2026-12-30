# Material priors

All densities are in kg/m³. The model uses interval midpoints. Intervals are fixed engineering priors, not per-object measurements or confidence intervals. Printed circuit board and battery cell are component proxies. Zero-density void is an additional state, separate from these 33 entries.

| Material | Lower | Upper | Midpoint | Kind |
|---|---:|---:|---:|---|
| steel | 7700 | 8050 | 7875 | material |
| cast iron | 6800 | 7800 | 7300 | material |
| aluminum | 2600 | 2800 | 2700 | material |
| copper | 8800 | 9000 | 8900 | material |
| brass | 8400 | 8700 | 8550 | material |
| bronze | 7400 | 8900 | 8150 | material |
| zinc alloy | 6500 | 7200 | 6850 | material |
| lead | 11000 | 11400 | 11200 | material |
| titanium | 4400 | 4600 | 4500 | material |
| metal | 2500 | 8000 | 5250 | material |
| plastic | 800 | 1500 | 1150 | material |
| rubber | 900 | 1500 | 1200 | material |
| silicone | 950 | 1350 | 1150 | material |
| wood | 350 | 950 | 650 | material |
| glass | 2200 | 2800 | 2500 | material |
| ceramic | 1800 | 2600 | 2200 | material |
| leather | 850 | 1200 | 1025 | material |
| fabric | 100 | 600 | 350 | material |
| paper/cardboard | 250 | 1000 | 625 | material |
| foam | 20 | 350 | 185 | material |
| stone | 2000 | 3000 | 2500 | material |
| concrete | 1800 | 2500 | 2150 | material |
| plaster | 700 | 1800 | 1250 | material |
| carbon fiber | 1450 | 1900 | 1675 | material |
| fiberglass | 1500 | 2100 | 1800 | material |
| wax | 850 | 1000 | 925 | material |
| aqueous liquid | 950 | 1150 | 1050 | material |
| oil | 750 | 950 | 850 | material |
| cosmetic/soap | 850 | 1300 | 1075 | material |
| food/organic content | 450 | 1400 | 925 | material |
| printed circuit board | 1600 | 2200 | 1900 | component_proxy |
| battery cell | 1800 | 3500 | 2650 | component_proxy |
| permanent magnet | 4800 | 7600 | 6200 | material |

## Candidate generation

`materials.py` first matches explicit material mentions in detailed component, component, then overall descriptions. Within each field, matches follow text order. Category rules then append likely materials. Candidates are deduplicated and limited to five. The generic fallback (plastic, steel, wood, glass, fabric) is used only if no candidates were found. Mass labels and dimensions are not used. Regex aliases and category rules are included in the code.

```bash
python material_candidates.py --description "plastic toolbox with metal handle" --product-hint "toolbox"
```
