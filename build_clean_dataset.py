"""Rebuild leakage-free train/validation/test splits from ./fabric-dataset.

* The original dataset is only READ (verified with a before/after manifest).
* Exact duplicates are grouped by SHA-256 of the file bytes; each group is one sample.
* One copy per group is kept and copied byte-for-byte (original format) into ./fabric-dataset-clean.
* Stratified ~70/15/15 split per class with a fixed seed (reproducible).

Usage:  python build_clean_dataset.py
Outputs: fabric-dataset-clean/, dataset-cleaning-report.csv,
         dataset-split-summary.json, dataset-leakage-audit.txt
"""
import csv
import hashlib
import json
import os
import shutil
import sys
from collections import defaultdict
from datetime import datetime

import numpy as np

SRC_ROOT = "fabric-dataset"
DST_ROOT = "fabric-dataset-clean"
ORIG_SPLITS = ["train", "validation", "test"]
NEW_SPLITS = ["train", "validation", "test"]
CLASSES = ["cotton-fabric", "denim-fabric", "silk-fabric", "nylon-fabric"]
RATIOS = {"train": 0.70, "validation": 0.15, "test": 0.15}
SEED = 42
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".ppm", ".tif", ".tiff", ".gif", ".webp")

REPORT_CSV = "dataset-cleaning-report.csv"
SUMMARY_JSON = "dataset-split-summary.json"
AUDIT_TXT = "dataset-leakage-audit.txt"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest(root):
    """path -> (size, mtime_ns) for every file under root: used to prove the source is unchanged."""
    out = {}
    for dirpath, _, files in os.walk(root):
        for f in files:
            p = os.path.join(dirpath, f)
            st = os.stat(p)
            out[os.path.relpath(p, root)] = (st.st_size, st.st_mtime_ns)
    return out


def split_counts(n):
    """Per-class sizes for ~70/15/15; validation and test get at least 1 each when n >= 3."""
    if n < 3:
        return None
    n_val = max(1, int(round(n * RATIOS["validation"])))
    n_test = max(1, int(round(n * RATIOS["test"])))
    n_train = n - n_val - n_test
    if n_train < 1:
        return None
    return {"train": n_train, "validation": n_val, "test": n_test}


def main():
    if not os.path.isdir(SRC_ROOT):
        sys.exit(f"{SRC_ROOT} not found")
    if os.path.exists(DST_ROOT):
        sys.exit(f"{DST_ROOT} already exists: delete it yourself if you want to rebuild.")

    src_manifest_before = manifest(SRC_ROOT)

    # ---- 1-2. Scan and hash every image -------------------------------------------------
    records, skipped = [], []
    for split in ORIG_SPLITS:
        for cls in CLASSES:
            folder = os.path.join(SRC_ROOT, split, cls)
            for f in sorted(os.listdir(folder)):
                p = os.path.join(folder, f)
                if not os.path.isfile(p):
                    continue
                if not f.lower().endswith(IMG_EXTS):
                    skipped.append(p)
                    continue
                records.append({"original_split": split, "class": cls, "original_filename": f,
                                "original_path": p.replace("\\", "/"), "sha256": sha256(p)})

    # ---- 3. Group exact duplicates regardless of filename / split ------------------------
    groups = defaultdict(list)
    for r in records:
        groups[r["sha256"]].append(r)

    split_rank = {s: i for i, s in enumerate(ORIG_SPLITS)}
    conflicting = {h for h, rs in groups.items() if len({r["class"] for r in rs}) > 1}

    # Deterministic group ids (sorted by hash) and retained copy (first by original split, then filename)
    group_ids = {h: f"G{i:05d}" for i, h in enumerate(sorted(groups))}
    retained = {}
    for h, rs in groups.items():
        rs.sort(key=lambda r: (split_rank[r["original_split"]], r["original_filename"]))
        if h not in conflicting:
            retained[h] = rs[0]

    # ---- 6-7. Stratified split per class over UNIQUE hashes -------------------------------
    rng = np.random.default_rng(SEED)
    assignment, problems, class_plan = {}, [], {}
    for cls in CLASSES:
        hashes = sorted(h for h, r in retained.items() if r["class"] == cls)
        plan = split_counts(len(hashes))
        if plan is None:
            problems.append(f"{cls}: only {len(hashes)} unique image(s); cannot populate train/validation/test.")
            continue
        order = [hashes[i] for i in rng.permutation(len(hashes))]
        class_plan[cls] = plan
        a = plan["train"]
        b = a + plan["validation"]
        for h in order[:a]:
            assignment[h] = "train"
        for h in order[a:b]:
            assignment[h] = "validation"
        for h in order[b:]:
            assignment[h] = "test"

    if problems:
        print("Cannot build a valid split:")
        for p in problems:
            print("  -", p)
        sys.exit(1)

    # ---- 4. Copy one file per unique hash, byte-for-byte --------------------------------
    used_names = defaultdict(set)   # (split, class) -> names
    new_path = {}
    for h in sorted(assignment, key=lambda h: (retained[h]["class"], retained[h]["original_path"])):
        r = retained[h]
        split, cls = assignment[h], r["class"]
        name = r["original_filename"]
        if name in used_names[(split, cls)]:          # same filename, different content
            name = f"{r['original_split']}_{name}"
        assert name not in used_names[(split, cls)]
        used_names[(split, cls)].add(name)
        dst_dir = os.path.join(DST_ROOT, split, cls)
        os.makedirs(dst_dir, exist_ok=True)
        dst = os.path.join(dst_dir, name)
        shutil.copy2(r["original_path"], dst)
        new_path[h] = dst.replace("\\", "/")
    for split in NEW_SPLITS:                           # make sure every class folder exists
        for cls in CLASSES:
            os.makedirs(os.path.join(DST_ROOT, split, cls), exist_ok=True)

    # ---- Cleaning report -------------------------------------------------------------
    rows = []
    for h in sorted(groups, key=lambda h: group_ids[h]):
        for r in groups[h]:
            if h in conflicting:
                status = "removed_label_conflict"
            elif r is retained[h]:
                status = "retained"
            else:
                status = "removed_duplicate"
            rows.append({
                **{k: r[k] for k in ["original_split", "class", "original_filename", "original_path", "sha256"]},
                "duplicate_group": group_ids[h],
                "group_size": len(groups[h]),
                "group_original_splits": ";".join(sorted({x["original_split"] for x in groups[h]}, key=split_rank.get)),
                "status": status,
                "retained_copy": "" if h in conflicting else retained[h]["original_path"],
                "new_split": assignment.get(h, "") if status == "retained" else "",
                "new_path": new_path.get(h, "") if status == "retained" else "",
            })
    with open(REPORT_CSV, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---- A-C. Verify the NEW dataset by re-hashing what is on disk -----------------------
    hash_locations = defaultdict(list)
    counts = {s: {c: 0 for c in CLASSES} for s in NEW_SPLITS}
    for split in NEW_SPLITS:
        for cls in CLASSES:
            folder = os.path.join(DST_ROOT, split, cls)
            for f in sorted(os.listdir(folder)):
                hash_locations[sha256(os.path.join(folder, f))].append((split, cls, f))
                counts[split][cls] += 1

    cross_split = {h: l for h, l in hash_locations.items() if len({x[0] for x in l}) > 1}
    within_split = {h: l for h, l in hash_locations.items()
                    if any(sum(1 for x in l if x[0] == s) > 1 for s in NEW_SPLITS)}
    empty = [(s, c) for s in NEW_SPLITS for c in CLASSES if counts[s][c] == 0]
    copies_ok = all(h in hash_locations for h in assignment) and len(hash_locations) == len(assignment)

    src_manifest_after = manifest(SRC_ROOT)
    source_unchanged = src_manifest_before == src_manifest_after

    checks = {
        "A_no_hash_in_multiple_splits": not cross_split,
        "B_no_repeated_image_within_any_split": not within_split,
        "C_all_classes_nonzero_in_all_splits": not empty,
        "copied_files_match_retained_hashes": copies_ok,
        "original_dataset_unchanged": source_unchanged,
    }

    # ---- Summary JSON ------------------------------------------------------------------
    orig_counts = {s: {c: sum(1 for r in records if r["original_split"] == s and r["class"] == c) for c in CLASSES}
                   for s in ORIG_SPLITS}
    unique_per_class = {c: sum(1 for r in retained.values() if r["class"] == c) for c in CLASSES}
    summary = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "source": SRC_ROOT, "destination": DST_ROOT,
        "seed": SEED, "target_ratios": RATIOS, "class_order": CLASSES,
        "original_counts": orig_counts,
        "original_total_images": len(records),
        "unique_images_total": len(retained),
        "unique_images_per_class": unique_per_class,
        "duplicate_files_removed": sum(1 for r in rows if r["status"] == "removed_duplicate"),
        "label_conflict_groups_removed": len(conflicting),
        "non_image_files_skipped": skipped,
        "final_counts": counts,
        "final_totals_per_split": {s: sum(counts[s].values()) for s in NEW_SPLITS},
        "final_ratios_per_class": {c: {s: round(counts[s][c] / unique_per_class[c], 4) for s in NEW_SPLITS}
                                   for c in CLASSES},
        "checks": checks,
    }
    with open(SUMMARY_JSON, "w") as fh:
        json.dump(summary, fh, indent=2)

    # ---- Leakage audit text ------------------------------------------------------------
    dup_groups = [h for h, rs in groups.items() if len(rs) > 1]
    def pair_count(a, b):
        return sum(1 for h in dup_groups if {a, b} <= {r["original_split"] for r in groups[h]})
    L = []
    L.append("FABRIC DATASET LEAKAGE AUDIT")
    L.append(f"Generated: {summary['created']}   Seed: {SEED}   Method: SHA-256 of file bytes (exact duplicates only)")
    L.append("")
    L.append("== ORIGINAL DATASET (fabric-dataset/, read-only) ==")
    L.append(f"Image files scanned: {len(records)}   Non-image files skipped: {len(skipped)}")
    L.append(f"Unique SHA-256 hashes: {len(groups)}   Duplicate groups (size > 1): {len(dup_groups)}")
    L.append(f"Redundant duplicate files: {len(records) - len(groups)}")
    L.append(f"Groups spanning train & validation: {pair_count('train', 'validation')}")
    L.append(f"Groups spanning train & test:       {pair_count('train', 'test')}")
    L.append(f"Groups spanning validation & test:  {pair_count('validation', 'test')}")
    L.append(f"Groups with copies inside the same original split: "
             f"{sum(1 for h in dup_groups if any(sum(1 for r in groups[h] if r['original_split'] == s) > 1 for s in ORIG_SPLITS))}")
    L.append(f"Groups with conflicting class labels (excluded): {len(conflicting)}")
    L.append("")
    L.append("== CLEAN DATASET (fabric-dataset-clean/) ==")
    L.append(f"{'class':<15}{'unique':>8}{'train':>8}{'val':>8}{'test':>8}")
    for c in CLASSES:
        L.append(f"{c:<15}{unique_per_class[c]:>8}{counts['train'][c]:>8}{counts['validation'][c]:>8}{counts['test'][c]:>8}")
    L.append(f"{'TOTAL':<15}{len(retained):>8}" + "".join(f"{summary['final_totals_per_split'][s]:>8}" for s in NEW_SPLITS))
    L.append("")
    L.append("== VERIFICATION (re-hashed from the files written to disk) ==")
    for k, v in checks.items():
        L.append(f"[{'PASS' if v else 'FAIL'}] {k}")
    L.append(f"Files in clean dataset: {sum(len(l) for l in hash_locations.values())}   Distinct hashes: {len(hash_locations)}")
    L.append("")
    L.append("== LIMITATIONS ==")
    L.append("Only byte-identical files are detected. Near-duplicates (re-encoded, resized, cropped or")
    L.append("lightly edited copies of the same photo) have different hashes and are NOT detected here;")
    L.append("a perceptual-hash audit would be needed to rule those out.")
    with open(AUDIT_TXT, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")

    print("\n".join(L))
    if not all(checks.values()):
        sys.exit("One or more verification checks FAILED.")


if __name__ == "__main__":
    main()
