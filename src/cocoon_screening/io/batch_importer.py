from __future__ import annotations

import csv

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import logging
import re

import cv2
import numpy as np
import pandas as pd
import pydicom

from src.cocoon_screening.io.atomic import commit_files, recover_commit, csv_bytes, image_bytes
from src.cocoon_screening.io.data import SUPPORTED_IMAGE_EXTENSIONS

IMAGE_ID_PATTERN = re.compile(r"^XR_(\d{6,})$")
ID_PREFIX_RE = re.compile(r"[A-Z]{2,4}")   # e.g. XR (UZH, legacy), BP; CTX is reserved for CT trays
REGISTRY_COLUMNS = ["batch_id", "image_id", "initial_dicom_name", "sop_instance_uid", "source_sha256"]
logger = logging.getLogger(__name__)


@dataclass
class BatchImportResult:
    batch_id: str
    discovered: int
    imported: int
    skipped_duplicates: int
    failed: int
    output_directory: Path


def read_registry(path):
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=REGISTRY_COLUMNS)
    table = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not {"batch_id", "image_id", "initial_dicom_name"}.issubset(table.columns):
        raise ValueError(f"Invalid image registry: {path}")
    if table["image_id"].eq("").any() or table["image_id"].duplicated().any():
        raise ValueError("Registry image IDs must be nonempty and unique.")
    for column in REGISTRY_COLUMNS:
        if column not in table:
            table[column] = ""
    return table


def load_existing_image_ids(image_registry_path):
    return set(read_registry(image_registry_path)["image_id"])


def adjust_dicom_exposure(pixels):
    pixels = np.asarray(pixels, dtype=np.float64)
    if pixels.size == 0 or not np.isfinite(pixels).all():
        raise ValueError("DICOM pixels must be nonempty and finite.")
    pixels = pixels - pixels.min()
    maximum = pixels.max()
    if maximum == 0:
        return np.zeros(pixels.shape, dtype=np.uint8)
    return (pixels / maximum * 255).astype(np.uint8)


def next_image_id(existing_ids, prefix="XR"):
    """Next number for `prefix`: each source numbers its own trays (XR_ = UZH, BP_ = Backyard Pollinator, ...)."""
    pattern = re.compile(rf"^{re.escape(prefix)}_(\d{{6,}})$")
    numbers = [int(m.group(1)) for value in existing_ids
               if (m := pattern.fullmatch(value))]
    return max(numbers, default=0) + 1


def _find_register(root):
    return next((d / "batches.csv" for d in [Path(root).resolve(), *Path(root).resolve().parents]
                 if (d / "batches.csv").exists()), None)


def check_batch_registered(root, batch_id):
    """Where a batch came from must be known before its scans are imported (TIS, 2026-11-27):
    datasets with a batch register (batches.csv next to image_registry.csv) refuse unregistered
    batches. The register is looked up in the dataset folder and its parents (a CT scan's own X-ray
    tray sits in interim/annotation_input/<source>/ct/<scan>/xray/, the register in interim/).
    Datasets without a register anywhere above them (a labeller's own copy) are not affected."""
    register = _find_register(root)
    if register is None:
        return
    with open(register, newline="", encoding="utf-8-sig") as f:
        known = {r["batch_id"] for r in csv.DictReader(f)}
    if batch_id not in known:
        raise ValueError(f"Batch {batch_id!r} has no origin registered yet. Where did these scans come from? "
                         f"Register it first (04_data: python scripts/batches.py add), then import again.")


def import_batch(batch_directory, output_directory, image_registry_path,
                 batch_id, output_format="jpg", id_prefix="XR"):
    batch_directory = Path(batch_directory).resolve()
    output_directory = Path(output_directory).resolve()
    image_registry_path = Path(image_registry_path).resolve()
    root = image_registry_path.parent
    if not output_directory.is_relative_to(root):
        raise ValueError("Output images must be within the registry's dataset directory.")
    output_format = output_format.lower().lstrip(".")
    if "." + output_format not in SUPPORTED_IMAGE_EXTENSIONS:
        raise ValueError(f"Unsupported output format: {output_format}")
    batch_id = batch_id.strip()
    if not batch_id:
        raise ValueError("Batch ID cannot be empty.")
    check_batch_registered(root, batch_id)
    if _find_register(root) is not None and batch_directory.name.upper() != batch_id.upper():
        # with a batch register, the folder IS the batch (annotation_input/<source>/<batch>/): a typo in the
        # dialog must not file a new source's scans under another batch (review round 3)
        raise ValueError(f"Batch ID {batch_id!r} does not match the folder {batch_directory.name!r}: "
                         f"use the folder's name as the batch ID.")
    dicom_files = sorted(path for path in batch_directory.iterdir()
                         if path.is_file() and path.suffix.lower() in {"", ".dcm"})
    output_directory.mkdir(parents=True, exist_ok=True)
    journal = root / ".import.pending.json"
    recover_commit(journal)
    table = read_registry(image_registry_path)
    # Reserve IDs from actual files too, including exports absent from a registry.
    files = {p.stem: p for p in output_directory.iterdir() if p.is_file()}
    used_ids = set(table["image_id"]) | set(files)
    renames = root / "tray_renames.csv"          # retired ids (renamed trays) are never handed out again
    if renames.exists():
        used_ids |= set(pd.read_csv(renames, dtype=str)["old"].dropna())
    if not ID_PREFIX_RE.fullmatch(id_prefix) or id_prefix == "CTX":
        raise ValueError(f"tray id prefix {id_prefix!r}: 2-4 capital letters, not CTX")
    next_id = next_image_id(used_ids, id_prefix)
    known_uids = set(table["sop_instance_uid"]) - {""}
    known_hashes = set(table["source_sha256"]) - {""}
    imported = skipped = failed = 0

    for dicom_file in dicom_files:
        try:
            with dicom_file.open("rb") as stream:
                digest = sha256()
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            source_hash = digest.hexdigest()
            data = pydicom.dcmread(dicom_file)
            uid = str(getattr(data, "SOPInstanceUID", "")).strip()
            if source_hash in known_hashes or (uid and uid in known_uids):
                skipped += 1
                continue
            pixels = adjust_dicom_exposure(data.pixel_array)
            if pixels.ndim != 2:
                raise ValueError("Only single-frame grayscale X-rays are supported.")

            # Upgrade legacy rows only when the original name/batch AND the
            # encoded image agree. Names alone are not proof of duplication.
            legacy = table.loc[
                table["batch_id"].eq(batch_id)
                & table["initial_dicom_name"].eq(dicom_file.name)
                & table["source_sha256"].eq("")
            ]
            matched = None
            for index, row in legacy.iterrows():
                old_path = files.get(row["image_id"])
                if old_path and old_path.read_bytes() == image_bytes(pixels, old_path):
                    matched = index
                    break
            if matched is not None:
                updated = table.copy()
                updated.loc[matched, ["sop_instance_uid", "source_sha256"]] = [uid, source_hash]
                commit_files(journal, {image_registry_path: csv_bytes(updated)})
                table = updated
                known_hashes.add(source_hash)
                if uid:
                    known_uids.add(uid)
                skipped += 1
                continue

            new_id = f"{id_prefix}_{next_id:06d}"
            while new_id in used_ids or any(output_directory.glob(new_id + ".*")):
                next_id += 1
                new_id = f"{id_prefix}_{next_id:06d}"
            output_file = output_directory / f"{new_id}.{output_format}"
            encoded = image_bytes(pixels, output_file)
            updated = pd.concat([table, pd.DataFrame([{
                "batch_id": batch_id, "image_id": new_id,
                "initial_dicom_name": dicom_file.name,
                "sop_instance_uid": uid, "source_sha256": source_hash,
            }])], ignore_index=True)
            # A staged image + registry are recoverable together on the next run.
            commit_files(journal, {
                output_file: encoded, image_registry_path: csv_bytes(updated),
            })
            table = updated
            files[new_id] = output_file
            used_ids.add(new_id)
            known_hashes.add(source_hash)
            if uid:
                known_uids.add(uid)
            next_id += 1
            imported += 1
        except Exception:
            if journal.exists():
                # Stop before another file can overwrite an interrupted commit.
                raise RuntimeError(
                    "Import interrupted while saving. Retry this import to recover "
                    "the staged image and registry."
                )
            failed += 1
            logger.exception("Failed to import DICOM file: %s", dicom_file)

    logger.info("Import %s: %s imported, %s duplicates, %s failed",
                batch_id, imported, skipped, failed)
    return BatchImportResult(batch_id, len(dicom_files), imported, skipped,
                             failed, output_directory)
