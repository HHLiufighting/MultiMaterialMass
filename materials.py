#!/usr/bin/env python3
"""Controlled material candidates for the Image2Mass Amazon records.

The source descriptions are already image-grounded Qwen3-VL outputs.  This
module extracts explicit material mentions and adds conservative category
priors for products whose important mass-bearing parts are commonly hidden.
It deliberately has no access to dimensions or weight labels.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any


METHOD_VERSION = "material_candidates_v1"
DESCRIPTION_FIELDS = (
    "detailed_component_description",
    "component_description",
    "overall_description",
)


@dataclass(frozen=True)
class MaterialDefinition:
    density_low_kg_m3: float
    density_high_kg_m3: float
    aliases: tuple[str, ...]
    kind: str = "material"


MATERIALS: dict[str, MaterialDefinition] = {
    "steel": MaterialDefinition(7700.0, 8050.0, (r"stainless(?:\s+steel)?", r"carbon steel", r"\bsteel\b")),
    "cast iron": MaterialDefinition(6800.0, 7800.0, (r"cast iron", r"wrought iron", r"\biron\b")),
    "aluminum": MaterialDefinition(2600.0, 2800.0, (r"\balumin(?:um|ium)\b", r"aluminum alloy", r"aluminium alloy")),
    "copper": MaterialDefinition(8800.0, 9000.0, (r"\bcopper\b", r"copper wire", r"copper winding")),
    "brass": MaterialDefinition(8400.0, 8700.0, (r"\bbrass\b",)),
    "bronze": MaterialDefinition(7400.0, 8900.0, (r"\bbronze\b",)),
    "zinc alloy": MaterialDefinition(6500.0, 7200.0, (r"zinc alloy", r"die[ -]?cast zinc", r"\bzinc\b")),
    "lead": MaterialDefinition(11000.0, 11400.0, (r"lead[ -]?acid", r"lead weight", r"made of lead")),
    "titanium": MaterialDefinition(4400.0, 4600.0, (r"\btitanium\b",)),
    "metal": MaterialDefinition(2500.0, 8000.0, (r"\bmetal(?:lic)?\b", r"metal alloy")),
    "plastic": MaterialDefinition(
        800.0,
        1500.0,
        (
            r"\bplastic\b", r"\bacrylic\b", r"\bresin\b", r"plexiglass",
            r"polycarbonate", r"polyethylene", r"polypropylene", r"polystyrene",
            r"\bABS\b", r"\bPVC\b",
        ),
    ),
    "rubber": MaterialDefinition(900.0, 1500.0, (r"\brubber\b", r"elastomer")),
    "silicone": MaterialDefinition(950.0, 1350.0, (r"\bsilicone\b",)),
    "wood": MaterialDefinition(
        350.0,
        950.0,
        (r"\bwood(?:en)?\b", r"hardwood", r"softwood", r"plywood", r"fiberboard", r"\bMDF\b", r"particle board", r"\bbamboo\b"),
    ),
    "glass": MaterialDefinition(2200.0, 2800.0, (r"\bglass\b", r"tempered glass", r"crystal glass")),
    "ceramic": MaterialDefinition(1800.0, 2600.0, (r"\bceramic\b", r"\bporcelain\b", r"earthenware", r"stoneware")),
    "leather": MaterialDefinition(850.0, 1200.0, (r"\bleather\b", r"faux leather", r"\bPU leather\b")),
    "fabric": MaterialDefinition(
        100.0,
        600.0,
        (r"\bfabric\b", r"\bcloth\b", r"\btextile\b", r"\bcotton\b", r"\bpolyester\b", r"\bnylon\b", r"\bcanvas\b", r"\bfelt\b", r"\bwool\b", r"\bvelvet\b"),
    ),
    "paper/cardboard": MaterialDefinition(250.0, 1000.0, (r"\bpaper\b", r"\bcardboard\b", r"\bcarton\b", r"paperboard")),
    "foam": MaterialDefinition(20.0, 350.0, (r"\bfoam\b", r"\bsponge\b", r"memory foam", r"polystyrene foam")),
    "stone": MaterialDefinition(2000.0, 3000.0, (r"\bstone\b", r"\bmarble\b", r"\bgranite\b", r"\bslate\b")),
    "concrete": MaterialDefinition(1800.0, 2500.0, (r"\bconcrete\b", r"\bcement\b")),
    "plaster": MaterialDefinition(700.0, 1800.0, (r"\bplaster\b", r"\bgypsum\b")),
    "carbon fiber": MaterialDefinition(1450.0, 1900.0, (r"carbon fiber", r"carbon fibre")),
    "fiberglass": MaterialDefinition(1500.0, 2100.0, (r"\bfiberglass\b", r"glass fiber", r"glass fibre")),
    "wax": MaterialDefinition(850.0, 1000.0, (r"\bwax\b", r"paraffin")),
    "aqueous liquid": MaterialDefinition(950.0, 1150.0, (r"\bwater\b", r"aqueous", r"water[ -]?based liquid")),
    "oil": MaterialDefinition(750.0, 950.0, (r"\boil\b", r"oil[ -]?based liquid")),
    "cosmetic/soap": MaterialDefinition(850.0, 1300.0, (r"\bsoap\b", r"\bshampoo\b", r"\blotion\b", r"\bcream\b", r"\bgel\b", r"\bcosmetic\b")),
    "food/organic content": MaterialDefinition(
        450.0,
        1400.0,
        (r"\bfood\b", r"\bcandy\b", r"\bchocolate\b", r"\bgrain\b", r"\bseed\b", r"\bcoffee\b", r"\btea leaves\b"),
    ),
    "printed circuit board": MaterialDefinition(
        1600.0,
        2200.0,
        (r"printed circuit board", r"circuit board", r"\bPCB\b", r"electronic board"),
        kind="component_proxy",
    ),
    "battery cell": MaterialDefinition(
        1800.0,
        3500.0,
        (r"battery cell", r"lithium[ -]?ion", r"rechargeable battery", r"battery pack"),
        kind="component_proxy",
    ),
    "permanent magnet": MaterialDefinition(4800.0, 7600.0, (r"permanent magnet", r"\bmagnet\b", r"magnetic core")),
}


@dataclass(frozen=True)
class CategoryRule:
    name: str
    patterns: tuple[str, ...]
    materials: tuple[str, ...]


CATEGORY_RULES: tuple[CategoryRule, ...] = (
    CategoryRule(
        "battery_or_power_pack",
        (r"\bbatter(?:y|ies)\b", r"power bank", r"battery pack", r"lead[ -]?acid"),
        ("battery cell", "steel", "copper", "plastic", "lead"),
    ),
    CategoryRule(
        "electronic_device",
        (
            r"\bprinter\b", r"\bscanner\b", r"\bcomputer\b", r"\blaptop\b", r"\btablet\b",
            r"\bsmartphone\b", r"\btelephone\b", r"\bcamera\b", r"\btelevision\b", r"\bmonitor\b",
            r"\brouter\b", r"\bmodem\b", r"\breceiver\b", r"\bamplifier\b", r"\bspeaker\b",
            r"\bprojector\b", r"\bcontroller\b", r"\bpower supply\b", r"\bcharger\b", r"\badapter\b",
            r"\belectronic(?:s)?\b", r"\bcircuit\b", r"\bsensor\b", r"\bdetector\b",
        ),
        ("plastic", "steel", "aluminum", "copper", "printed circuit board"),
    ),
    CategoryRule(
        "electromechanical_device",
        (
            r"\bmotor\b", r"\bpump\b", r"\bfan\b", r"\bvacuum\b", r"\bcompressor\b",
            r"\bdrill\b", r"\bgrinder\b", r"\bblender\b", r"\bmixer\b", r"electric shaver",
            r"hair dryer", r"power tool", r"electric toothbrush",
        ),
        ("steel", "copper", "aluminum", "plastic", "rubber"),
    ),
    CategoryRule(
        "lighting_or_lamp",
        (r"\blamp\b", r"light fixture", r"ceiling light", r"desk light", r"flashlight", r"lantern"),
        ("steel", "aluminum", "plastic", "glass", "copper"),
    ),
    CategoryRule(
        "lock_or_structural_hardware",
        (
            r"\block\b", r"door hardware", r"window hardware", r"\bhinge\b", r"\blatch\b",
            r"\bbracket\b", r"\bclamp\b", r"\bfastener\b", r"\bhasp\b",
        ),
        ("steel", "zinc alloy", "aluminum", "brass", "plastic"),
    ),
    CategoryRule(
        "hand_tool",
        (
            r"\bhammer\b", r"\bwrench\b", r"\bscrewdriver\b", r"\bpliers\b", r"\bchisel\b",
            r"\bknife\b", r"\bscissors\b", r"\bsaw\b", r"\bpunch\b", r"\bhand tool\b",
        ),
        ("steel", "plastic", "rubber", "wood", "aluminum"),
    ),
    CategoryRule(
        "vehicle_or_machine_part",
        (
            r"automotive", r"vehicle part", r"car part", r"motorcycle", r"\bbrake\b", r"\bclutch\b",
            r"\bgear\b", r"\bbearing\b", r"\baxle\b", r"\bpiston\b", r"ignition coil",
        ),
        ("steel", "aluminum", "plastic", "rubber", "copper"),
    ),
    CategoryRule(
        "clock_or_watch",
        (r"\bclock\b", r"\bwatch\b", r"\btimer\b", r"\bchronometer\b"),
        ("steel", "plastic", "glass", "brass", "printed circuit board"),
    ),
    CategoryRule(
        "appliance",
        (
            r"\bappliance\b", r"coffee machine", r"coffee maker", r"toaster", r"microwave", r"refrigerator",
            r"dishwasher", r"washing machine", r"air conditioner", r"humidifier", r"dehumidifier",
        ),
        ("steel", "plastic", "copper", "aluminum", "glass"),
    ),
    CategoryRule(
        "upholstered_furniture",
        (r"\bsofa\b", r"\bcouch\b", r"\barmchair\b", r"office chair", r"dining chair", r"\bottoman\b", r"upholstered"),
        ("wood", "steel", "fabric", "foam", "plastic"),
    ),
    CategoryRule(
        "bag_or_footwear",
        (r"\bbackpack\b", r"\bhandbag\b", r"\bsuitcase\b", r"\bbriefcase\b", r"\bshoe\b", r"\bboot\b", r"\bsandal\b"),
        ("fabric", "leather", "plastic", "rubber", "foam"),
    ),
    CategoryRule(
        "cookware",
        (r"frying pan", r"\bskillet\b", r"saucepan", r"cooking pot", r"stock pot", r"dutch oven", r"cookware"),
        ("steel", "aluminum", "cast iron", "glass", "plastic"),
    ),
    CategoryRule(
        "insulated_container",
        (r"\bthermos\b", r"vacuum flask", r"insulated bottle", r"travel mug"),
        ("steel", "plastic", "silicone", "glass"),
    ),
    CategoryRule(
        "plumbing_fixture",
        (r"\bfaucet\b", r"\bvalve\b", r"shower head", r"pipe fitting", r"plumbing", r"\bbidet\b"),
        ("brass", "steel", "plastic", "rubber", "ceramic"),
    ),
    CategoryRule(
        "electronic_toy",
        (r"electronic toy", r"remote[ -]?control(?:led)? toy", r"radio[ -]?controlled", r"battery[ -]?powered toy"),
        ("plastic", "steel", "copper", "printed circuit board", "battery cell"),
    ),
)


COMPILED_ALIASES = {
    name: tuple(re.compile(pattern, re.IGNORECASE) for pattern in definition.aliases)
    for name, definition in MATERIALS.items()
}
COMPILED_CATEGORY_RULES = tuple(
    (rule, tuple(re.compile(pattern, re.IGNORECASE) for pattern in rule.patterns))
    for rule in CATEGORY_RULES
)
GENERIC_FALLBACK = ("plastic", "steel", "wood", "glass", "fabric")


def _candidate(name: str, source: str, confidence: float, evidence: str) -> dict[str, Any]:
    definition = MATERIALS[name]
    low = definition.density_low_kg_m3
    high = definition.density_high_kg_m3
    return {
        "name": name,
        "density_low_kg_m3": low,
        "density_high_kg_m3": high,
        "density_mid_kg_m3": 0.5 * (low + high),
        "candidate_kind": definition.kind,
        "source": source,
        "confidence": confidence,
        "evidence": evidence,
    }


def explicit_materials(record: dict[str, Any]) -> list[dict[str, Any]]:
    matches: dict[str, tuple[int, int, str, str]] = {}
    for field_index, field_name in enumerate(DESCRIPTION_FIELDS):
        value = str(record.get(field_name, ""))
        for material_name, patterns in COMPILED_ALIASES.items():
            for pattern in patterns:
                match = pattern.search(value)
                if match is None:
                    continue
                key = (field_index, match.start())
                previous = matches.get(material_name)
                if previous is None or key < previous[:2]:
                    matches[material_name] = (field_index, match.start(), field_name, match.group(0))
                break

    ordered = sorted(matches.items(), key=lambda item: (item[1][0], item[1][1], item[0]))
    result = []
    for material_name, (_, _, field_name, matched_text) in ordered:
        result.append(_candidate(material_name, "explicit_description", 0.90, f"{field_name}:{matched_text}"))
    return result


def infer_material_info(
    record: dict[str, Any], product_hint: str = "", max_materials: int = 5
) -> dict[str, Any]:
    if max_materials < 1:
        raise ValueError("max_materials must be positive")

    descriptions = {field: str(record.get(field, "")) for field in DESCRIPTION_FIELDS}
    category_text = " ".join((*descriptions.values(), product_hint))
    candidates: dict[str, dict[str, Any]] = {}
    for item in explicit_materials(descriptions):
        candidates.setdefault(item["name"], item)

    matched_rules = []
    for rule, patterns in COMPILED_CATEGORY_RULES:
        matched = next((pattern.search(category_text) for pattern in patterns if pattern.search(category_text)), None)
        if matched is None:
            continue
        matched_rules.append(rule.name)
        for material_name in rule.materials:
            candidates.setdefault(
                material_name,
                _candidate(material_name, "category_prior", 0.45, f"{rule.name}:{matched.group(0)}"),
            )

    if not candidates:
        for material_name in GENERIC_FALLBACK:
            candidates[material_name] = _candidate(
                material_name, "generic_fallback", 0.15, "no explicit material or category rule"
            )

    selected = list(candidates.values())[:max_materials]
    explicit_count = sum(item["source"] == "explicit_description" for item in selected)
    inferred_count = sum(item["source"] == "category_prior" for item in selected)
    fallback_count = sum(item["source"] == "generic_fallback" for item in selected)
    review_reasons = []
    if fallback_count:
        review_reasons.append("generic_fallback")
    if explicit_count == 0 and inferred_count:
        review_reasons.append("category_prior_without_explicit_material")

    return {
        "method": METHOD_VERSION,
        "candidates": selected,
        "matched_category_rules": matched_rules,
        "explicit_candidate_count": explicit_count,
        "inferred_candidate_count": inferred_count,
        "fallback_candidate_count": fallback_count,
        "needs_review": bool(review_reasons),
        "review_reasons": review_reasons,
    }

