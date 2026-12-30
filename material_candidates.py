#!/usr/bin/env python3
"""Generate up to five candidates from English descriptions without mass labels."""
import argparse
import json
from materials import infer_material_info

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--description', required=True)
    p.add_argument('--component-description', default='')
    p.add_argument('--detailed-description', default='')
    p.add_argument('--product-hint', default='')
    p.add_argument('--max-materials', type=int, default=5, choices=range(1, 6))
    a = p.parse_args()
    record = dict(overall_description=a.description, component_description=a.component_description,
                  detailed_component_description=a.detailed_description)
    print(json.dumps(infer_material_info(record, a.product_hint, a.max_materials), ensure_ascii=False, indent=2))
