"""Traceable source descriptions, deliberately distinct from visual review."""
from __future__ import annotations

import gzip
import csv
import json
from pathlib import Path
import re
import struct

from .common import atomic_json, read_json

CONTAINERS = re.compile(r"\b(baskets?|vases?|bowls?|cups?|mugs?|buckets?|pails?|bins?|wastebaskets?|trash\s*cans?|dustbins?|planters?|flower\s*pots?|jars?|urns?|pitchers?|jugs?|pots?|saucepans?|stockpots?|basins?|bathtubs?|sinks?|crates?|tubs?|tureens?|casseroles?|bottles?|canisters?|bags?|sacks?|pouches|pouch|containers?|drawers?|storage chests?|storage boxes|open boxes)\b", re.I)
NON_CONTAINERS = re.compile(r"\b(beds?|sofas?|couches|couch|armchairs?|chairs?|loveseats?|mattresses|mattress|pillows?|cushions?|shelves|shelf|bookcases?|bookshelves|racks?|cabinets?|desks?|tables?|stools?|benches|bench|lamps?|shoes?|sneakers?|boots?|sandals?|hats?|helmets?|pants|trousers|shirts?|jackets?|statues?|figurines?|sculptures?|rocks?|stones?|mountains?|terrain|buildings?|houses?|castles?|bridges?|cars?|trucks?|boats?|ships?|airplanes?|vehicles?|humans?|characters?|people|persons?|skulls?|heads?|animals?)\b", re.I)
OCCUPIED = re.compile(r"\b(potted|flower arrangement|bouquet|flowers? in|plants? in|artificial plant|artificial flower|faux plant|faux flower|silk plant|silk flower|cactus|succulent|bonsai)\b", re.I)
NOT_OBJECT = re.compile(r"\b(lamps?|lamp shade|lampshade|lighting|chandeliers?|candlesticks?|candle\s*holders?|tealight|basketball|bowl chair|egg chair|cup holder|mug holder|pot holder|bowl stand|planter stand|plant stand|lids? for)\b", re.I)
VESSEL_TYPES = re.compile(r"\b(drinkware|wineglass|tumbler|goblet|chalice|wine glass|beer glass|drinking glass|glass\.n\.02|trays?|dishes|dish|troughs?|mortars?|umbrella stand|bidets?)\b", re.I)
PERFORATED_TYPES = re.compile(r"\b(baskets?|hampers?|crates?|laundry bins?|wire bins?)\b", re.I)
FILLED = re.compile(r"\b(basket|bowl|crate|bag)\s+of\s+(apples|fruit|fruits|eggs|bread|vegetables)|\bvase\s+with\s+flowers\b", re.I)


def semantic_class(labels):
    text = " ".join(labels).replace("_", " ")
    occupied = OCCUPIED.search(text) or FILLED.search(text)
    if occupied:
        return "occupied_container", occupied.group()
    if NOT_OBJECT.search(text):
        return "non_container", NOT_OBJECT.search(text).group()
    # Dedicated container terms outrank generic furniture words in compound names.
    # Empty geometry is still required: a named pot with a closed lid cannot pass.
    match = CONTAINERS.search(text) or VESSEL_TYPES.search(text)
    if match:
        return "container", match.group()
    match = NON_CONTAINERS.search(text)
    if match:
        return "non_container", match.group()
    return "unknown", None


def build_index(source_root, output):
    """Index available annotations; do not infer labels for unannotated objects."""
    source_root, output = Path(source_root), Path(output)
    rows = {}
    abo_ids = {p.stem for p in (source_root / "abo/3dmodels/original").rglob("*.glb")}
    for path in sorted((source_root / "abo/listings/metadata").glob("*.json.gz")):
        with gzip.open(path, "rt") as stream:
            for line in stream:
                row = json.loads(line)
                if row["item_id"] not in abo_ids:
                    continue
                labels = [v["value"] for key in ("item_name", "product_type") for v in row.get(key, [])
                          if "value" in v and v.get("language_tag", "en").startswith("en")]
                if labels:
                    rows["abo/" + row["item_id"]] = {"labels": labels, "source": str(path), "method": "dataset_annotation"}
    lvis = source_root / "objaverse-v1/lvis-annotations.json.gz"
    if lvis.exists():
        for label, ids in json.load(gzip.open(lvis, "rt")).items():
            for oid in ids:
                key = "objaverse/" + oid
                rows.setdefault(key, {"labels": [], "source": str(lvis), "method": "dataset_annotation"})["labels"].append(label)
    hssd = output.parent / "semantic-sources/hssd-objects.csv"
    if hssd.exists():
        with hssd.open(newline="") as stream:
            for row in csv.DictReader(stream):
                labels = [row[k] for k in ("name", "wnsynsetkey", "main_category", "super_category") if row.get(k)]
                rows["hssd/" + row["id"]] = {"labels": labels, "source": str(hssd),
                    "source_url": "https://huggingface.co/datasets/hssd/hssd-hab/blob/main/semantics/objects.csv",
                    "method": "dataset_annotation"}
    atomic_json(output, rows)
    return rows


def describe(record, index, reviews):
    source = record["source"]
    key = source["dataset"] + "/" + source["object_id"]
    if key in reviews and reviews[key].get("source_sha256") == source.get("source_sha256"):
        review = reviews[key]
        return {**review, "labels": [review["label"]], "reviewed": True,
                "allows_perforated_walls": bool(PERFORATED_TYPES.search(review["label"]))}
    evidence = dict(index.get(key, {}))
    if source["dataset"] == "3dfuture":
        evidence = {"labels": [source["object_id"].rsplit("_", 1)[0]], "source": "original object category prefix", "method": "dataset_category"}
    if not evidence or source["dataset"] == "objaverse":
        path = Path(source.get("origin", {}).get("path", source["mesh"]))
        labels = list(evidence.get("labels", []))
        added_title = False
        try:
            stat = path.stat()
            if (source.get("verified_size", stat.st_size) != stat.st_size or
                    source.get("verified_mtime_ns", stat.st_mtime_ns) != stat.st_mtime_ns):
                raise ValueError("Source changed since measurement")
            with path.open("rb") as stream:
                header = stream.read(20)
                if len(header) == 20 and header[:4] == b"glTF" and header[16:20] == b"JSON":
                    size = struct.unpack_from("<I", header, 12)[0]
                    if size <= 16 * 1024 * 1024:
                        gltf = json.loads(stream.read(size))
                        title = gltf.get("asset", {}).get("extras", {}).get("title")
                        if isinstance(title, str) and title not in labels:
                            labels.append(title)
                            added_title = True
        except (OSError, ValueError, TypeError):
            pass
        evidence = ({**evidence, "labels": labels, "embedded_title_source": str(path),
                     "method": "dataset_annotation_and_embedded_title" if added_title else evidence["method"]} if evidence else
                    {"labels": labels, "source": str(path), "method": "embedded_source_title" if labels else "unannotated"})
    cls, matched = semantic_class(evidence.get("labels", []))
    return {**evidence, "class": cls, "matched_term": matched, "reviewed": False,
            "allows_perforated_walls": bool(PERFORATED_TYPES.search(" ".join(evidence.get("labels", [])).replace("_", " ")))}
