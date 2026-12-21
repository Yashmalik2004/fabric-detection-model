"""Compare the clean-dataset custom CNN and ResNet50 experiments.

Reads ONLY the "_clean" outputs written by main.ipynb (cells 33-55) plus the notebook's
execution timing metadata, verifies them against each other, and writes:
    clean_model_comparison.json, clean_model_comparison.csv, clean_model_comparison.png

No comparison is made with the original (contaminated) CNN results or the old 251-image sample.
"""
import json
import os
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.gridspec import GridSpec
from matplotlib.ticker import MaxNLocator
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

CLASSES = ["cotton-fabric", "denim-fabric", "silk-fabric", "nylon-fabric"]
SHORT = {c: c.split("-")[0].capitalize() for c in CLASSES}
MODELS = {
    "cnn": {
        "name": "Custom CNN",
        "metrics": "cnn_clean_metrics.json",
        "predictions": "cnn_clean_predictions.csv",
        "report": "cnn_clean_classification_report.json",
        "confusion": "cnn_clean_confusion_matrix.csv",
        "history": "cnn_clean_training_history.csv",
        "model": "fabric_detection_model_clean.keras",
        "train_cell_ids": ["cnn-clean-05"],
    },
    "resnet": {
        "name": "ResNet50",
        "metrics": "resnet50_metrics_clean.json",
        "predictions": "resnet50_test_predictions_clean.csv",
        "report": "resnet50_classification_report_clean.csv",
        "confusion": "resnet50_confusion_matrix_clean.csv",
        "history": "resnet50_training_history_clean.csv",
        "model": "resnet50_fabric_classifier_clean.keras",
        "train_cell_ids": ["resnet50-clean-05", "resnet50-clean-06"],
    },
}
OUT_JSON, OUT_CSV, OUT_PNG = "clean_model_comparison.json", "clean_model_comparison.csv", "clean_model_comparison.png"

# Reference palette (validated categorical slots 1 & 2) and neutral text inks
COLOR = {"cnn": "#257de0", "resnet": "#f47230"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
ALPHA = 0.05
BOOT_N, BOOT_SEED = 5000, 0


def training_seconds(cell_ids):
    """Wall time of the training cells, from the timing metadata nbclient recorded in main.ipynb."""
    nb = json.load(open("main.ipynb", encoding="utf-8"))
    by_id = {c["metadata"].get("id"): c for c in nb["cells"]}
    total = 0.0
    for cid in cell_ids:
        ex = by_id[cid]["metadata"]["execution"]
        t0 = datetime.fromisoformat(ex["iopub.execute_input"].replace("Z", "+00:00"))
        t1 = datetime.fromisoformat(ex["shell.execute_reply"].replace("Z", "+00:00"))
        total += (t1 - t0).total_seconds()
    return total


def load(key):
    m = MODELS[key]
    for f in ["metrics", "predictions", "report", "confusion", "history", "model"]:
        assert os.path.isfile(m[f]) and os.path.getsize(m[f]) > 0, f"missing/empty: {m[f]}"
    d = {"metrics": json.load(open(m["metrics"])),
         "pred": pd.read_csv(m["predictions"]),
         "history": pd.read_csv(m["history"]),
         "confusion": pd.read_csv(m["confusion"], index_col=0)}
    d["report"] = (json.load(open(m["report"])) if m["report"].endswith(".json")
                   else pd.read_csv(m["report"], index_col=0).to_dict(orient="index"))
    d["train_seconds"] = training_seconds(m["train_cell_ids"])
    return d


def recompute(pred):
    y, p = pred["Actual Fabric"], pred["Predicted Fabric"]
    prc, rec, f1, sup = precision_recall_fscore_support(y, p, labels=CLASSES, average=None, zero_division=0)
    mac = precision_recall_fscore_support(y, p, labels=CLASSES, average="macro", zero_division=0)
    wei = precision_recall_fscore_support(y, p, labels=CLASSES, average="weighted", zero_division=0)
    return {"accuracy": accuracy_score(y, p), "precision_macro": mac[0], "recall_macro": mac[1], "f1_macro": mac[2],
            "precision_weighted": wei[0], "recall_weighted": wei[1], "f1_weighted": wei[2],
            "per_class": {c: {"precision": prc[i], "recall": rec[i], "f1-score": f1[i], "support": int(sup[i])}
                          for i, c in enumerate(CLASSES)},
            "confusion_matrix": confusion_matrix(y, p, labels=CLASSES).tolist()}


def verify(key, d, r):
    """Saved metrics JSON, classification report and confusion CSV must match the predictions file."""
    t = d["metrics"]["test_clean_split"]
    checks = {}
    checks["n_images == 509"] = t["n_images"] == len(d["pred"]) == 509
    # accuracy comes from Keras evaluate() (float32): allow float32 rounding; sklearn-derived metrics must match exactly
    checks["metrics.accuracy"] = abs(t["accuracy"] - r["accuracy"]) < 1e-6
    for k in ["precision_macro", "recall_macro", "f1_macro", "precision_weighted", "recall_weighted", "f1_weighted"]:
        checks[f"metrics.{k}"] = abs(t[k] - r[k]) < 1e-9
    for c in CLASSES:
        for k in ["precision", "recall", "f1-score"]:
            checks[f"report.{c}.{k}"] = abs(float(d["report"][c][k]) - r["per_class"][c][k]) < 1e-9
            checks[f"metrics.per_class.{c}.{k}"] = abs(t["per_class"][c][k] - r["per_class"][c][k]) < 1e-9
        checks[f"report.{c}.support"] = int(float(d["report"][c]["support"])) == r["per_class"][c]["support"]
    checks["confusion_csv"] = d["confusion"].loc[CLASSES, CLASSES].values.tolist() == r["confusion_matrix"]
    checks["metrics.confusion_matrix"] = t["confusion_matrix"] == r["confusion_matrix"]
    checks["class_order"] = d["metrics"]["class_order"] == CLASSES
    checks["dataset"] = d["metrics"]["dataset"].rstrip("/").endswith("fabric-dataset-clean")
    checks["Result column"] = ((d["pred"]["Actual Fabric"] == d["pred"]["Predicted Fabric"])
                               == (d["pred"]["Result"] == "Correct")).all()
    failed = [k for k, v in checks.items() if not v]
    assert not failed, f"{key}: saved results disagree with predictions: {failed}"
    return len(checks)


def selected_epoch(key, d):
    """Epoch whose weights the final model uses, per each experiment's own (validation-only) selection rule."""
    h = d["history"]
    if key == "cnn":            # EarlyStopping(monitor=val_accuracy, restore_best_weights=True)
        i = int(h["val_accuracy"].idxmax())
        rule = "max val_accuracy (EarlyStopping restore_best_weights)"
    else:                       # EarlyStopping(monitor=val_loss) per stage; fine-tuning kept only if its best val_loss is lower
        stage = "fine_tune" if d["metrics"]["training"]["final_model_uses_fine_tuning"] else "head"
        i = int(h[h["stage"] == stage]["val_loss"].idxmin())
        rule = f"min val_loss within selected stage '{stage}'"
    return {"epoch": int(h.loc[i, "epoch"]), "val_accuracy": float(h.loc[i, "val_accuracy"]),
            "val_loss": float(h.loc[i, "val_loss"]), "rule": rule}


def mcnemar(correct_a, correct_b):
    only_a, only_b = int(np.sum(correct_a & ~correct_b)), int(np.sum(~correct_a & correct_b))
    p = 1.0 if only_a + only_b == 0 else float(binomtest(only_b, only_a + only_b, 0.5).pvalue)
    return only_a, only_b, p


def bootstrap_diff(y, pa, pb):
    """Paired bootstrap 95% CI of (ResNet50 - CNN) for accuracy and macro F1."""
    rng = np.random.default_rng(BOOT_SEED)
    y, pa, pb = np.asarray(y), np.asarray(pa), np.asarray(pb)
    n = len(y)
    acc, mf1 = [], []
    for _ in range(BOOT_N):
        idx = rng.integers(0, n, n)
        acc.append(np.mean(pb[idx] == y[idx]) - np.mean(pa[idx] == y[idx]))
        fa = precision_recall_fscore_support(y[idx], pa[idx], labels=CLASSES, average="macro", zero_division=0)[2]
        fb = precision_recall_fscore_support(y[idx], pb[idx], labels=CLASSES, average="macro", zero_division=0)[2]
        mf1.append(fb - fa)
    ci = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return {"accuracy_diff_95ci": ci(acc), "macro_f1_diff_95ci": ci(mf1), "n_resamples": BOOT_N, "seed": BOOT_SEED}


def fmt_dur(s):
    return f"{int(s // 60)} min {int(round(s % 60))} s"


def main():
    D = {k: load(k) for k in MODELS}
    R = {k: recompute(D[k]["pred"]) for k in MODELS}
    n_checks = {k: verify(k, D[k], R[k]) for k in MODELS}

    # Same 509 test images, same labels, same order
    key = ["Actual Fabric", "Image Name"]
    pair = D["cnn"]["pred"][key + ["Predicted Fabric"]].merge(
        D["resnet"]["pred"][key + ["Predicted Fabric"]], on=key, suffixes=("_cnn", "_resnet"), validate="one_to_one")
    same_images = len(pair) == len(D["cnn"]["pred"]) == len(D["resnet"]["pred"]) == 509
    assert same_images, "the two experiments were not evaluated on the same test images"
    assert D["cnn"]["metrics"]["dataset_counts"] == D["resnet"]["metrics"]["dataset_counts"], "different splits"

    y = pair["Actual Fabric"].values
    pc, pr = pair["Predicted Fabric_cnn"].values, pair["Predicted Fabric_resnet"].values
    ok_c, ok_r = pc == y, pr == y
    overall_mcn = mcnemar(ok_c, ok_r)
    boot = bootstrap_diff(y, pc, pr)
    class_mcn = {c: mcnemar(ok_c[y == c], ok_r[y == c]) for c in CLASSES}

    sel = {k: selected_epoch(k, D[k]) for k in MODELS}

    # ---------------- comparison table ----------------
    rows = [("Test accuracy", "accuracy"), ("Macro precision", "precision_macro"),
            ("Macro recall", "recall_macro"), ("Macro F1", "f1_macro"), ("Weighted F1", "f1_weighted")]
    table = [{"Metric": n, "Custom CNN": R["cnn"][k], "ResNet50": R["resnet"][k],
              "Difference (ResNet50 - CNN)": R["resnet"][k] - R["cnn"][k]} for n, k in rows]
    for c in CLASSES:
        for m in ["precision", "recall", "f1-score"]:
            a, b = R["cnn"]["per_class"][c][m], R["resnet"]["per_class"][c][m]
            table.append({"Metric": f"{SHORT[c]} {m.replace('-score', '')}", "Custom CNN": a, "ResNet50": b,
                          "Difference (ResNet50 - CNN)": b - a})
    table += [
        {"Metric": "Training duration (s)", "Custom CNN": D["cnn"]["train_seconds"], "ResNet50": D["resnet"]["train_seconds"],
         "Difference (ResNet50 - CNN)": D["resnet"]["train_seconds"] - D["cnn"]["train_seconds"]},
        {"Metric": "Best validation accuracy", "Custom CNN": float(D["cnn"]["history"]["val_accuracy"].max()),
         "ResNet50": float(D["resnet"]["history"]["val_accuracy"].max()), "Difference (ResNet50 - CNN)": None},
        {"Metric": "Best validation loss", "Custom CNN": float(D["cnn"]["history"]["val_loss"].min()),
         "ResNet50": float(D["resnet"]["history"]["val_loss"].min()), "Difference (ResNet50 - CNN)": None},
        {"Metric": "Selected-epoch validation accuracy", "Custom CNN": sel["cnn"]["val_accuracy"],
         "ResNet50": sel["resnet"]["val_accuracy"], "Difference (ResNet50 - CNN)": None},
        {"Metric": "Selected-epoch validation loss", "Custom CNN": sel["cnn"]["val_loss"],
         "ResNet50": sel["resnet"]["val_loss"], "Difference (ResNet50 - CNN)": None},
        {"Metric": "Epochs completed", "Custom CNN": len(D["cnn"]["history"]), "ResNet50": len(D["resnet"]["history"]),
         "Difference (ResNet50 - CNN)": None},
        {"Metric": "Test samples", "Custom CNN": len(pc), "ResNet50": len(pr), "Difference (ResNet50 - CNN)": None},
    ]
    pd.DataFrame(table).to_csv(OUT_CSV, index=False)

    # ---------------- interpretation (computed, significance-gated) ----------------
    diff_acc = R["resnet"]["accuracy"] - R["cnn"]["accuracy"]
    diff_mf1 = R["resnet"]["f1_macro"] - R["cnn"]["f1_macro"]
    sig = overall_mcn[2] < ALPHA
    ci_mf1 = boot["macro_f1_diff_95ci"]
    mf1_sig = ci_mf1[0] > 0 or ci_mf1[1] < 0
    leader_acc = "ResNet50" if diff_acc > 0 else "Custom CNN" if diff_acc < 0 else "neither"
    leader_mf1 = "ResNet50" if diff_mf1 > 0 else "Custom CNN" if diff_mf1 < 0 else "neither"
    if sig and mf1_sig and leader_acc == leader_mf1:
        overall = (f"{leader_acc} performs better overall on the 509-image clean test split: accuracy "
                   f"{diff_acc*100:+.2f} pts (McNemar p={overall_mcn[2]:.4g}) and macro F1 {diff_mf1:+.4f} "
                   f"(95% bootstrap CI {ci_mf1[0]:+.4f} to {ci_mf1[1]:+.4f}).")
    elif sig or mf1_sig:
        clear = ("both differences are statistically clear but point in opposite directions" if (sig and mf1_sig)
                 else f"only the {'accuracy' if sig else 'macro F1'} difference is statistically clear")
        overall = (f"Mixed evidence: higher accuracy = {leader_acc} ({diff_acc*100:+.2f} pts ResNet50-CNN, "
                   f"McNemar p={overall_mcn[2]:.4g}); higher macro F1 = {leader_mf1} ({diff_mf1:+.4f}, "
                   f"95% CI {ci_mf1[0]:+.4f} to {ci_mf1[1]:+.4f}); {clear}.")
    else:
        overall = (f"No statistically clear overall winner: accuracy difference {diff_acc*100:+.2f} pts "
                   f"(McNemar p={overall_mcn[2]:.4g}), macro F1 difference {diff_mf1:+.4f} "
                   f"(95% CI {ci_mf1[0]:+.4f} to {ci_mf1[1]:+.4f}).")
    per_class_text = {}
    for c in CLASSES:
        fa, fb = R["cnn"]["per_class"][c]["f1-score"], R["resnet"]["per_class"][c]["f1-score"]
        ra, rb = R["cnn"]["per_class"][c]["recall"], R["resnet"]["per_class"][c]["recall"]
        oa, ob, p = class_mcn[c]
        better = "ResNet50" if fb > fa else "Custom CNN" if fb < fa else "tie"
        per_class_text[c] = {
            "higher_f1": better, "f1_cnn": fa, "f1_resnet50": fb, "recall_cnn": ra, "recall_resnet50": rb,
            "n_test": int(np.sum(y == c)), "only_cnn_correct": oa, "only_resnet50_correct": ob,
            "recall_mcnemar_p": p, "recall_difference_significant": p < ALPHA,
            "summary": (f"{SHORT[c]} (n={int(np.sum(y == c))}): higher F1 = {better} ({fa:.3f} vs {fb:.3f}); "
                        f"recall {ra:.3f} vs {rb:.3f}, McNemar p={p:.3g}"
                        + ("" if p < ALPHA else " (recall difference not statistically significant)")),
        }

    report = {
        "generated": datetime.now().isoformat(timespec="seconds"),
        "dataset": "fabric-dataset-clean (SHA-256 deduplicated, stratified 70/15/15, seed 42)",
        "test_set": {"n_images": int(len(y)), "identical_for_both_models": same_images,
                     "per_class": {c: int(np.sum(y == c)) for c in CLASSES}},
        "split_counts": D["cnn"]["metrics"]["dataset_counts"],
        "models": {
            k: {"name": MODELS[k]["name"], "model_file": MODELS[k]["model"],
                "test": {kk: R[k][kk] for kk in ["accuracy", "precision_macro", "recall_macro", "f1_macro",
                                                  "precision_weighted", "recall_weighted", "f1_weighted"]},
                "test_loss": D[k]["metrics"]["test_clean_split"]["loss"],
                "per_class": R[k]["per_class"], "confusion_matrix": R[k]["confusion_matrix"],
                "epochs_completed": int(len(D[k]["history"])),
                "best_val_accuracy": float(D[k]["history"]["val_accuracy"].max()),
                "best_val_loss": float(D[k]["history"]["val_loss"].min()),
                "selected_checkpoint": sel[k],
                "training_seconds": D[k]["train_seconds"], "training_duration": fmt_dur(D[k]["train_seconds"]),
                "consistency_checks_passed": n_checks[k]}
            for k in MODELS
        },
        "resnet50_training_detail": D["resnet"]["metrics"]["training"],
        "statistics": {
            "overall_mcnemar": {"only_cnn_correct": overall_mcn[0], "only_resnet50_correct": overall_mcn[1],
                                "p_value": overall_mcn[2], "alpha": ALPHA},
            "paired_bootstrap_resnet50_minus_cnn": boot,
        },
        "interpretation": {
            "overall": overall,
            "per_class": {c: v["summary"] for c, v in per_class_text.items()},
            "causality_caveat": (
                "Any difference cannot be attributed to architecture alone. Besides the architecture, the two "
                "experiments differ in transfer learning (ResNet50 starts from ImageNet weights, the CNN from "
                "random initialisation), input resolution (224x224 vs 128x128), preprocessing (ResNet50 "
                "preprocess_input vs rescale 1/255), class weighting (ResNet50 uses balanced class weights, "
                "the CNN does not), augmentation (ResNet50 adds vertical flips and small shifts with reflect "
                "padding), training schedule (two-stage head + conv5 fine-tuning vs single stage) and "
                "checkpoint-selection criterion (val_loss vs val_accuracy). Each run used one seed, so "
                "run-to-run variance is not measured. Silk (n=30) and nylon (n=34) have small test sets; "
                "their per-class metrics are uncertain."),
        },
        "per_class_detail": per_class_text,
        "experimental_differences": {
            "input_size": {"Custom CNN": "128x128", "ResNet50": "224x224"},
            "pretrained_weights": {"Custom CNN": "none (random init)", "ResNet50": "ImageNet"},
            "class_weights": {"Custom CNN": "none", "ResNet50": D["resnet"]["metrics"]["config"]["class_weight"]},
            "preprocessing": {"Custom CNN": D["cnn"]["metrics"]["config"]["preprocessing"],
                              "ResNet50": D["resnet"]["metrics"]["config"]["preprocessing"]},
            "augmentation": {"Custom CNN": D["cnn"]["metrics"]["config"]["augmentation"],
                             "ResNet50": "rotation_range=10, width/height_shift=0.05, zoom_range=0.1, horizontal+vertical flip, fill_mode=reflect"},
            "early_stopping": {"Custom CNN": D["cnn"]["metrics"]["config"]["early_stopping"],
                               "ResNet50": D["resnet"]["metrics"]["config"]["early_stopping"]},
            "same_dataset_and_split": True,
        },
        "data_usage": ("Both models were fitted on the clean train split; early stopping and (for ResNet50) the "
                       "keep-fine-tuning decision used only the clean validation split; the clean test split was "
                       "used once, for the final evaluation reported here."),
        "excluded_comparisons": "No comparison with the original CNN results on the contaminated splits or the earlier 251-image sample.",
        "table": table,
    }
    with open(OUT_JSON, "w") as fh:
        json.dump(report, fh, indent=2)

    plot(D, R, sel, report)
    print(json.dumps({"overall": overall, "per_class": report["interpretation"]["per_class"]}, indent=2))
    print("\nSaved:", OUT_JSON, OUT_CSV, OUT_PNG)


def plot(D, R, sel, report):
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.edgecolor": "#cccccc", "axes.titleweight": "bold",
                         "axes.titlesize": 11, "axes.titlecolor": INK})
    fig = plt.figure(figsize=(18, 16), facecolor="white")
    gs = GridSpec(3, 6, figure=fig, height_ratios=[1.0, 0.8, 0.85], hspace=0.42, wspace=0.6,
                  top=0.95, bottom=0.05)
    labels = [SHORT[c] for c in CLASSES]

    # Row 1: side-by-side confusion matrices (counts, shaded by row-normalised recall; one sequential hue)
    for j, k in enumerate(["cnn", "resnet"]):
        ax = fig.add_subplot(gs[0, 3 * j:3 * j + 3])
        cm = np.array(R[k]["confusion_matrix"])
        norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        for a in range(4):
            for b in range(4):
                ax.text(b, a, f"{cm[a, b]}\n{norm[a, b]:.0%}", ha="center", va="center", fontsize=10,
                        color="white" if norm[a, b] > 0.6 else INK)
        ax.set_xticks(range(4), labels)
        ax.set_yticks(range(4), labels)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(f"{MODELS[k]['name']}: confusion matrix  (acc {R[k]['accuracy']:.1%}, macro F1 {R[k]['f1_macro']:.3f})")
        for s in ax.spines.values():
            s.set_visible(False)

    # Row 2: per-class precision / recall / F1
    x = np.arange(4)
    w = 0.38
    for j, (m, title) in enumerate([("precision", "Precision"), ("recall", "Recall"), ("f1-score", "F1-score")]):
        ax = fig.add_subplot(gs[1, 2 * j:2 * j + 2])
        for i, k in enumerate(["cnn", "resnet"]):
            vals = [R[k]["per_class"][c][m] for c in CLASSES]
            ax.bar(x + (i - 0.5) * (w + 0.02), vals, width=w, color=COLOR[k], label=MODELS[k]["name"], zorder=3)
        ax.set_xticks(x, labels)
        ax.set_ylim(0, 1.05)
        ax.set_title(f"Per-class {title.lower()} (test, n=509)")
        ax.grid(axis="y", color=GRID, zorder=0)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
        if j == 1:   # one shared legend, below the middle panel, clear of the bars
            ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)

    # Row 3: training curves (one measure per axis; solid = train, dashed = validation)
    for j, metric in enumerate(["accuracy", "loss"]):
        ax = fig.add_subplot(gs[2, 3 * j:3 * j + 3])
        for k in ["cnn", "resnet"]:
            h = D[k]["history"]
            ax.plot(h["epoch"], h[metric], color=COLOR[k], lw=2, label=f"{MODELS[k]['name']} train")
            ax.plot(h["epoch"], h[f"val_{metric}"], color=COLOR[k], lw=2, ls="--", label=f"{MODELS[k]['name']} validation")
            ax.plot(sel[k]["epoch"], sel[k][f"val_{metric}"], "o", ms=8, color=COLOR[k], mec="white", mew=2, zorder=5)
        hr = D["resnet"]["history"]
        if (hr["stage"] == "fine_tune").any():
            ax.axvline(hr[hr["stage"] == "head"]["epoch"].max() + 0.5, color="#999999", lw=1, ls=":")
            ax.text(hr[hr["stage"] == "head"]["epoch"].max() + 0.7, ax.get_ylim()[1], "ResNet50 fine-tuning",
                    va="top", fontsize=9, color=INK2)
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylabel(metric.capitalize())
        ax.set_title(f"Training vs validation {metric}  (dot = selected checkpoint, chosen on validation)")
        ax.grid(color=GRID)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
        ax.legend(frameon=False, fontsize=9)

    fig.suptitle("Custom CNN vs ResNet50 on the leakage-free fabric dataset (same 509-image test split)",
                 fontsize=15, fontweight="bold", y=0.985)
    caveat = ("Not an architecture-only comparison: ResNet50 uses ImageNet pretraining, 224x224 input and balanced class weights; "
              "the CNN uses random init, 128x128 input and no class weights. Single seed per model; silk n=30, nylon n=34.")
    fig.text(0.5, 0.005, caveat, ha="center", fontsize=9.5, color=INK2)
    fig.savefig(OUT_PNG, dpi=110, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()
