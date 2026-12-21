"""Classify fabric images with the trained ResNet50 model (inference only).

Uses resnet50_fabric_classifier_clean.keras (trained on fabric-dataset-clean/) and the same input
pipeline as the ResNet50 evaluation generator in main.ipynb:
    keras load_img(color_mode="rgb", target_size=(224, 224), interpolation="bilinear")
    -> img_to_array (float32) -> tensorflow.keras.applications.resnet50.preprocess_input
Class order: cotton-fabric, denim-fabric, silk-fabric, nylon-fabric.
The model is only used for prediction; its weights are never changed or saved.

Single image (shows the image and the class probabilities):
    venv\\Scripts\\python.exe predict_fabric.py path\\to\\image.jpg
Folder (every image in the folder, results saved to a new CSV):
    venv\\Scripts\\python.exe predict_fabric.py --folder path\\to\\folder [--output results.csv] [--recursive]
"""
import argparse
import csv
import os
import sys
from datetime import datetime

CLASS_NAMES = ["cotton-fabric", "denim-fabric", "silk-fabric", "nylon-fabric"]
IMG_SIZE = 224
INTERPOLATION = "bilinear"
BATCH_SIZE = 16
DEFAULT_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "resnet50_fabric_classifier_clean.keras")
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp")
DATASET_DIRS = ("fabric-dataset", "fabric-dataset-clean")


class ImageError(Exception):
    pass


# --------------------------------------------------------------------------- model & preprocessing
def load_model(path):
    if not os.path.isfile(path):
        sys.exit(f"Error: model file not found: {path}")
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf
    try:
        model = tf.keras.models.load_model(path, compile=False)   # inference only: no optimizer/training state
    except Exception as e:
        sys.exit(f"Error: could not load model {path}: {e}")
    model.trainable = False
    if tuple(model.input_shape) != (None, IMG_SIZE, IMG_SIZE, 3) or tuple(model.output_shape) != (None, len(CLASS_NAMES)):
        sys.exit(f"Error: unexpected model shapes {model.input_shape} -> {model.output_shape}; "
                 f"expected (None, {IMG_SIZE}, {IMG_SIZE}, 3) -> (None, {len(CLASS_NAMES)}).")
    return model


def preprocess(path):
    """Exactly the evaluation-generator pipeline used for the ResNet50 validation/test splits."""
    from tensorflow.keras.applications.resnet50 import preprocess_input
    from tensorflow.keras.utils import img_to_array, load_img
    try:
        img = load_img(path, color_mode="rgb", target_size=(IMG_SIZE, IMG_SIZE), interpolation=INTERPOLATION)
    except Exception as e:
        if type(e).__name__ == "UnidentifiedImageError":
            raise ImageError("not a readable image (unrecognised format or corrupted file)") from None
        raise ImageError(f"not a readable image ({type(e).__name__}: {e})") from None
    x = img_to_array(img, dtype="float32")
    if hasattr(img, "close"):
        img.close()
    return preprocess_input(x)


def predict_arrays(model, arrays):
    import numpy as np
    probs = []
    for i in range(0, len(arrays), BATCH_SIZE):
        batch = np.stack(arrays[i:i + BATCH_SIZE])
        probs.append(model.predict_on_batch(batch))
    return np.concatenate(probs) if probs else np.zeros((0, len(CLASS_NAMES)))


# --------------------------------------------------------------------------- helpers
def validate_image_path(path):
    if not os.path.exists(path):
        raise ImageError("file does not exist")
    if not os.path.isfile(path):
        raise ImageError("path is not a file")
    if os.path.getsize(path) == 0:
        raise ImageError("file is empty")


def dataset_notice(path):
    parts = {p.lower() for p in os.path.normpath(os.path.abspath(path)).split(os.sep)}
    hit = [d for d in DATASET_DIRS if d in parts]
    if hit:
        return (f"Note: this image is inside '{hit[0]}/', so it is NOT a new image "
                "(it may have been used for training, validation or testing).")
    return None


def ranked(probs):
    return sorted(zip(CLASS_NAMES, probs), key=lambda t: t[1], reverse=True)


# --------------------------------------------------------------------------- single image
def run_single(args):
    try:
        validate_image_path(args.image)
    except ImageError as e:
        sys.exit(f"Error: {args.image}: {e}")
    model = load_model(args.model)
    try:
        x = preprocess(args.image)
    except ImageError as e:
        sys.exit(f"Error: {args.image}: {e}")
    probs = predict_arrays(model, [x])[0]
    order = ranked(probs)
    pred, conf = order[0]

    print(f"\nImage:            {os.path.abspath(args.image)}")
    note = dataset_notice(args.image)
    if note:
        print(note)
    print(f"Predicted fabric: {pred}")
    print(f"Confidence:       {conf * 100:.2f}%")
    print("\nClass probabilities (highest first):")
    for name, p in order:
        print(f"  {name:<14} {p * 100:6.2f}%")

    if args.no_show and not args.save_figure:
        return
    show_figure(args.image, order, show=not args.no_show, save_path=args.save_figure)


def show_figure(path, order, show=True, save_path=None):
    import matplotlib
    if not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        original = ImageOps.exif_transpose(im).convert("RGB")   # display only; the model input follows training exactly
    fig, (ax_img, ax_bar) = plt.subplots(1, 2, figsize=(11, 4.8), gridspec_kw={"width_ratios": [1.1, 1]})
    ax_img.imshow(original)
    ax_img.set_title(f"{os.path.basename(path)}  ({original.width}x{original.height})", fontsize=10, color="#191919")
    ax_img.axis("off")

    names = [n for n, _ in order][::-1]
    vals = [p for _, p in order][::-1]
    colors = ["#cccccc"] * (len(names) - 1) + ["#257de0"]          # highlight the predicted class
    ax_bar.barh(names, vals, color=colors, height=0.55, zorder=3)
    for y, v in enumerate(vals):
        ax_bar.text(min(v, 1.0) + 0.01, y, f"{v * 100:.2f}%", va="center", fontsize=10, color="#191919")
    ax_bar.set_xlim(0, 1.18)
    ax_bar.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    ax_bar.grid(axis="x", color="#e6e6e6", zorder=0)
    for s in ["top", "right"]:
        ax_bar.spines[s].set_visible(False)
    ax_bar.tick_params(colors="#666666")
    pred, conf = order[0]
    ax_bar.set_title(f"Predicted: {pred}  ({conf * 100:.2f}% confidence)", fontsize=11, fontweight="bold", color="#191919")
    fig.suptitle("ResNet50 fabric classifier (clean dataset)", fontsize=12, color="#191919")
    fig.tight_layout()
    if save_path:
        if os.path.exists(save_path):
            print(f"Warning: {save_path} already exists; figure not saved (choose another --save-figure name).")
        else:
            fig.savefig(save_path, dpi=120, bbox_inches="tight")
            print(f"Figure saved: {os.path.abspath(save_path)}")
    if show:
        plt.show()
    plt.close(fig)


# --------------------------------------------------------------------------- folder mode
def list_images(folder, recursive):
    found = []
    if recursive:
        for root, _, files in os.walk(folder):
            found += [os.path.join(root, f) for f in files if f.lower().endswith(IMAGE_EXTS)]
    else:
        found = [os.path.join(folder, f) for f in os.listdir(folder)
                 if f.lower().endswith(IMAGE_EXTS) and os.path.isfile(os.path.join(folder, f))]
    return sorted(found)


def print_table(rows):
    """Plain-ASCII table: image filename | predicted fabric | confidence."""
    headers = ("#", "Image", "Predicted fabric", "Confidence")
    body = [(str(i), *r) for i, r in enumerate(rows, start=1)]
    widths = [max(len(h), *(len(r[k]) for r in body)) for k, h in enumerate(headers)]
    right = {0, 3}                                     # right-align row number and confidence
    fmt = lambda cells: "| " + " | ".join(c.rjust(widths[k]) if k in right else c.ljust(widths[k])
                                           for k, c in enumerate(cells)) + " |"
    rule = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    print("\n" + rule)
    print(fmt(headers))
    print(rule)
    for r in body:
        print(fmt(r))
    print(rule)


def run_folder(args):
    folder = args.folder
    if not os.path.isdir(folder):
        sys.exit(f"Error: folder not found: {folder}")
    out = args.output or f"fabric_predictions_{os.path.basename(os.path.normpath(os.path.abspath(folder)))}_{datetime.now():%Y%m%d_%H%M%S}.csv"
    if os.path.exists(out) and not args.overwrite:
        sys.exit(f"Error: {out} already exists. Choose another --output name or pass --overwrite.")
    paths = list_images(folder, args.recursive)
    if not paths:
        sys.exit(f"Error: no images ({', '.join(IMAGE_EXTS)}) found in {folder}"
                 + ("" if args.recursive else " (use --recursive to include subfolders)"))
    if dataset_notice(folder):
        print("Note: this folder is inside a project dataset, so its images are NOT new images "
              "(they may have been used for training, validation or testing).")

    model = load_model(args.model)
    arrays, ok_paths, errors = [], [], {}
    for p in paths:
        try:
            validate_image_path(p)
            arrays.append(preprocess(p))
            ok_paths.append(p)
        except ImageError as e:
            errors[p] = str(e)
            print(f"Skipped {p}: {e}")
    probs = predict_arrays(model, arrays)
    by_path = dict(zip(ok_paths, probs))

    fields = ["Image Path", "Image Name", "Status", "Predicted Fabric", "Confidence"] + [f"P({c})" for c in CLASS_NAMES] + ["Error"]
    counts = {c: 0 for c in CLASS_NAMES}
    table_rows = []
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for p in paths:
            name = os.path.relpath(p, folder) if args.recursive else os.path.basename(p)
            row = {"Image Path": os.path.abspath(p), "Image Name": os.path.basename(p)}
            if p in by_path:
                pr = by_path[p]
                pred, conf = ranked(pr)[0]
                counts[pred] += 1
                row.update({"Status": "ok", "Predicted Fabric": pred, "Confidence": f"{conf:.6f}", "Error": ""})
                row.update({f"P({c})": f"{pr[i]:.6f}" for i, c in enumerate(CLASS_NAMES)})
                table_rows.append((name, pred, f"{conf * 100:.2f}%"))
            else:
                row.update({"Status": "error", "Error": errors[p]})
                table_rows.append((name, "ERROR: " + errors[p], "-"))
            w.writerow(row)

    print_table(table_rows)
    print(f"\nProcessed {len(paths)} file(s): {len(ok_paths)} predicted, {len(errors)} skipped.")
    for c, n in counts.items():
        print(f"  {c:<14} {n}")
    print(f"Predictions saved: {os.path.abspath(out)}")


# --------------------------------------------------------------------------- CLI
def main():
    ap = argparse.ArgumentParser(description="Classify fabric images with the trained ResNet50 model (inference only).")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("image", nargs="?", help="path to one image")
    src.add_argument("--folder", help="classify every image in this folder and save a CSV")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="path to the .keras model (default: %(default)s)")
    ap.add_argument("--output", help="folder mode: CSV path (default: fabric_predictions_<folder>_<timestamp>.csv)")
    ap.add_argument("--overwrite", action="store_true", help="folder mode: allow replacing an existing --output file")
    ap.add_argument("--recursive", action="store_true", help="folder mode: include subfolders")
    ap.add_argument("--no-show", action="store_true", help="single image: print results only, do not open a window")
    ap.add_argument("--save-figure", help="single image: also save the figure to this PNG path")
    args = ap.parse_args()
    run_folder(args) if args.folder else run_single(args)


if __name__ == "__main__":
    main()
