"""Terminal runner for the clean-dataset ResNet50 experiment in main.ipynb (cells 34-43).

Runs the notebook's OWN ResNet50 cell sources, read from main.ipynb at start-up, in this Python
process. It needs no Jupyter kernel, no VS Code and no Streamlit, only the venv's packages.
The CNN cells (45-55) and the original 32 cells are never executed.

The only additions are checkpoints at the two stage boundaries:
  * after stage 1 (cell 38): the best stage-1 weights (the same snapshot cell 38 builds), the
    stage-1 history/metrics, and the data-pipeline RNG state;
  * after stage 2 (cell 39): the final selected weights and the stage-2 decision/history.
On restart, cells 34-37 (setup, integrity check, generators, model build) are re-run, and any
completed stage is restored from its checkpoint instead of being retrained. A stage interrupted
midway is restarted from its beginning, because resuming mid-stage would change the early-stopping
state and therefore the methodology.

Usage (from the project directory):
  venv\\Scripts\\python.exe run_resnet50_clean.py           # train, resuming automatically if possible
  venv\\Scripts\\python.exe run_resnet50_clean.py --check   # cells 34-37 only: verify, no training, writes nothing
"""
import base64
import copy
import datetime as dt
import hashlib
import io
import json
import os
import pickle
import random
import re
import sys
import time
import traceback
import types

os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

NB_PATH = "main.ipynb"
CKPT_DIR = "resnet50_clean_checkpoints"
LOG_PATH = os.path.join(CKPT_DIR, "train_log.txt")
STATUS_PATH = os.path.join(CKPT_DIR, "status.json")
SIDE_NB_OUT = os.path.join(CKPT_DIR, "notebook_outputs_unsaved.json")
FIRST_ID, LAST_ID = "resnet50-clean-01", "resnet50-clean-10"
STAGE1_ID, STAGE2_ID = "resnet50-clean-05", "resnet50-clean-06"
FINAL_OUTPUTS = [
    "resnet50_fabric_classifier_clean.keras", "resnet50_test_predictions_clean.csv",
    "resnet50_classification_report_clean.csv", "resnet50_confusion_matrix_clean.csv",
    "resnet50_training_history_clean.csv", "resnet50_metrics_clean.json",
    "resnet50_training_curves_clean.png", "resnet50_confusion_matrix_clean.png",
]
CHECK_ONLY = "--check" in sys.argv[1:]


# ----------------------------------------------------------------------------- utilities
def now_iso():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def atomic_write(path, data, mode="w"):
    tmp = path + ".tmp"
    with open(tmp, mode, **({"encoding": "utf-8", "newline": "\n"} if "b" not in mode else {})) as fh:
        fh.write(data)
    os.replace(tmp, path)


ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def clean_progress(text):
    """Collapse carriage-return / backspace progress-bar redraws into their final state."""
    out_lines = []
    for line in text.split("\n"):
        buf = []
        for ch in line:
            if ch == "\b":
                if buf:
                    buf.pop()
            else:
                buf.append(ch)
        line = "".join(buf)
        if "\r" in line:
            parts = [p for p in line.split("\r") if p != ""]
            line = parts[-1] if parts else ""
        out_lines.append(line)
    return "\n".join(out_lines)


class Tee(io.TextIOBase):
    """Passes text to the terminal unchanged, and keeps a copy for the notebook cell and the log file."""

    def __init__(self, terminal, name, log_fh):
        self.terminal, self.name, self.log_fh = terminal, name, log_fh
        self.cell_buffer = None          # list of (name, text) while a cell runs
        self._pending = ""

    def write(self, s):
        self.terminal.write(s)
        self.terminal.flush()
        if self.cell_buffer is not None:
            self.cell_buffer.append((self.name, s))
        self._pending += s
        if "\n" in self._pending:
            done, self._pending = self._pending.rsplit("\n", 1)
            self.log_fh.write(ANSI_RE.sub("", clean_progress(done)) + "\n")
            self.log_fh.flush()
        return len(s)

    def flush(self):
        self.terminal.flush()

    def isatty(self):
        return self.terminal.isatty()

    @property
    def encoding(self):
        return getattr(self.terminal, "encoding", "utf-8")


def lines(s):
    return s.splitlines(keepends=True)


# ----------------------------------------------------------------------------- notebook
with open(NB_PATH, "rb") as fh:
    NB_BYTES = fh.read()
NB = json.loads(NB_BYTES.decode("utf-8"))
ORIG_NB = copy.deepcopy(NB)
ids = [c.get("metadata", {}).get("id") for c in NB["cells"]]
i_first, i_last = ids.index(FIRST_ID), ids.index(LAST_ID)
assert (i_first, i_last) == (33, 42), f"unexpected ResNet cell positions {(i_first + 1, i_last + 1)}"
RESNET_CELLS = list(range(i_first, i_last + 1))       # 0-based indices: notebook cells 34..43
assert all(NB["cells"][i]["cell_type"] == "code" for i in RESNET_CELLS)
SOURCES = {i: "".join(NB["cells"][i]["source"]) for i in RESNET_CELLS}
assert 'RESNET_BASE_DIR  = "./fabric-dataset-clean"' in SOURCES[i_first], "ResNet section is not configured for the clean dataset"
I_STAGE1, I_STAGE2 = ids.index(STAGE1_ID), ids.index(STAGE2_ID)

# Code fingerprint: a checkpoint is reused only if cells 34-39 are unchanged since it was written.
CODE_HASH = sha256_bytes("\n#####\n".join(SOURCES[i] for i in RESNET_CELLS if i <= I_STAGE2).encode())

nb_disk_hash = sha256_bytes(NB_BYTES)
cell_outputs, cell_exec_meta = {}, {}


def save_notebook():
    """Replace only the ResNet code cells' outputs/metadata; cells 1-32, the CNN section, the sources
    and the notebook metadata are copied unchanged from the file as it was at start-up."""
    global nb_disk_hash
    out = copy.deepcopy(ORIG_NB)
    for n, i in enumerate(RESNET_CELLS, start=1):
        if i not in cell_outputs:
            continue
        c = out["cells"][i]
        c["outputs"] = cell_outputs[i]
        c["execution_count"] = n
        c.setdefault("metadata", {})["execution"] = cell_exec_meta[i]
    for i, (a, b) in enumerate(zip(out["cells"], ORIG_NB["cells"])):
        if i not in RESNET_CELLS:
            assert a == b
        else:
            assert a["source"] == b["source"]
    assert out["metadata"] == ORIG_NB["metadata"] and len(out["cells"]) == len(ORIG_NB["cells"])
    data = json.dumps(out, indent=2, ensure_ascii=False) + "\n"
    with open(NB_PATH, "rb") as fh:
        current = sha256_bytes(fh.read())
    if current != nb_disk_hash:
        # Someone (e.g. VS Code) saved main.ipynb meanwhile: never overwrite their version.
        atomic_write(SIDE_NB_OUT, json.dumps({str(i + 1): {"outputs": cell_outputs[i], "execution": cell_exec_meta[i]}
                                              for i in cell_outputs}, indent=1))
        print(f"\n[runner] WARNING: main.ipynb was modified by another program; notebook NOT updated. "
              f"Cell outputs saved to {SIDE_NB_OUT} instead.", file=sys.__stdout__, flush=True)
        return
    atomic_write(NB_PATH, data)
    nb_disk_hash = sha256_bytes(data.encode("utf-8"))


# ----------------------------------------------------------------------------- execution
NS = {"__name__": "__main__"}
CURRENT_FIGS = []


def _capture_show(*_a, **_k):
    import matplotlib.pyplot as plt
    for num in plt.get_fignums():
        fig = plt.figure(num)
        b = io.BytesIO()
        fig.savefig(b, format="png", bbox_inches="tight")
        CURRENT_FIGS.append(base64.b64encode(b.getvalue()).decode("ascii"))
    plt.close("all")


def build_outputs(chunks, figs, extra_note=None):
    outs = []
    for name, text in chunks:
        if outs and outs[-1]["output_type"] == "stream" and outs[-1]["name"] == name:
            outs[-1]["_raw"] += text
        else:
            outs.append({"name": name, "output_type": "stream", "_raw": text})
    for o in outs:
        o["text"] = lines(clean_progress(o.pop("_raw")))
    outs = [o for o in outs if "".join(o["text"]).strip()]
    for f in figs:
        outs.append({"data": {"image/png": f, "text/plain": ["<Figure>"]}, "metadata": {}, "output_type": "display_data"})
    if extra_note:
        outs.append({"name": "stdout", "output_type": "stream", "text": lines(extra_note)})
    return outs


def set_status(**kw):
    status = {"updated": time.strftime("%Y-%m-%d %H:%M:%S"), "pid": os.getpid(), **kw}
    atomic_write(STATUS_PATH, json.dumps(status, indent=2))


def run_cell(i, code=None, label=None, record=True):
    n = i + 1
    src = SOURCES[i] if code is None else code
    print(f"\n[runner] ===== cell {n} ({label or 'notebook source'}) started {time.strftime('%H:%M:%S')} =====", flush=True)
    set_status(state="running", cell=n, label=label or "notebook source")
    chunks = []
    sys.stdout.cell_buffer = chunks
    sys.stderr.cell_buffer = chunks
    CURRENT_FIGS.clear()
    t_start, t0 = now_iso(), time.time()
    try:
        exec(compile(src, f"<main.ipynb cell {n}>", "exec"), NS)
    finally:
        sys.stdout.cell_buffer = sys.stderr.cell_buffer = None
    t_end = now_iso()
    secs = time.time() - t0
    print(f"[runner] ===== cell {n} finished in {secs:.0f}s =====", flush=True)
    if record:
        cell_outputs[i] = build_outputs(chunks, list(CURRENT_FIGS))
        cell_exec_meta[i] = {"iopub.status.busy": t_start, "iopub.execute_input": t_start,
                             "shell.execute_reply": t_end, "iopub.status.idle": t_end}
    return secs


# ----------------------------------------------------------------------------- checkpoints
def ckpt(name):
    return os.path.join(CKPT_DIR, name)


def save_weights_by_path(path, variables):
    import numpy as np
    paths = [v.path for v in variables]
    assert len(set(paths)) == len(paths), "variable paths are not unique"
    b = io.BytesIO()
    np.savez(b, *[np.asarray(v.numpy() if hasattr(v, "numpy") else v) for v in variables])
    atomic_write(path + ".npz", b.getvalue(), mode="wb")
    atomic_write(path + ".paths.json", json.dumps(paths))


def save_snapshot(path, snapshot):
    import numpy as np
    paths = list(snapshot)
    b = io.BytesIO()
    np.savez(b, *[snapshot[p] for p in paths])
    atomic_write(path + ".npz", b.getvalue(), mode="wb")
    atomic_write(path + ".paths.json", json.dumps(paths))


def load_snapshot(path):
    import numpy as np
    paths = json.load(open(path + ".paths.json"))
    arrs = np.load(path + ".npz")
    return {p: arrs[f"arr_{k}"] for k, p in enumerate(paths)}


def assign_snapshot(model, snap):
    assert {v.path for v in model.weights} == set(snap), "checkpoint does not match the model's variables"
    for v in model.weights:
        assert tuple(v.shape) == snap[v.path].shape, v.path
        v.assign(snap[v.path])


def hist_to_json(h):
    return {k: [float(x) for x in v] for k, v in h.history.items()}


def load_state(name):
    p = ckpt(name)
    if not os.path.exists(p):
        return None
    st = json.load(open(p))
    if st.get("code_hash") != CODE_HASH:
        sys.exit(f"[runner] {p} was written by different ResNet cell code. Delete {CKPT_DIR}\\ to start fresh.")
    return st


def write_stage1_checkpoint(secs):
    import numpy as np
    save_snapshot(ckpt("stage1_best"), NS["resnet_head_snapshot"])
    td = NS["resnet_train_data"]
    rng = {"np_random": np.random.get_state(), "py_random": random.getstate(),
           "train_index_array": td.index_array, "train_batch_index": getattr(td, "batch_index", None),
           "train_total_batches_seen": getattr(td, "total_batches_seen", None)}
    atomic_write(ckpt("stage1_rng.pkl"), pickle.dumps(rng), mode="wb")
    state = {"code_hash": CODE_HASH, "written": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": secs,
             "resnet_head_best_val_loss": NS["resnet_head_best_val_loss"],
             "resnet_head_epochs_run": NS["resnet_head_epochs_run"],
             "history": hist_to_json(NS["resnet_history_head"]),
             "cell_outputs": cell_outputs[I_STAGE1], "cell_exec_meta": cell_exec_meta[I_STAGE1]}
    atomic_write(ckpt("stage1_state.json"), json.dumps(state))          # written last = commit marker
    print(f"[runner] stage-1 checkpoint saved to {CKPT_DIR}\\", flush=True)


def restore_stage1(st):
    import numpy as np
    snap = load_snapshot(ckpt("stage1_best"))
    assign_snapshot(NS["resnet_model"], snap)
    NS["resnet_head_snapshot"] = snap
    NS["resnet_history_head"] = types.SimpleNamespace(history=st["history"])
    NS["resnet_head_best_val_loss"] = st["resnet_head_best_val_loss"]
    NS["resnet_head_epochs_run"] = st["resnet_head_epochs_run"]
    rng = pickle.load(open(ckpt("stage1_rng.pkl"), "rb"))
    np.random.set_state(rng["np_random"])
    random.setstate(rng["py_random"])
    td = NS["resnet_train_data"]
    td.index_array = rng["train_index_array"]
    if rng["train_batch_index"] is not None:
        td.batch_index = rng["train_batch_index"]
    if rng["train_total_batches_seen"] is not None:
        td.total_batches_seen = rng["train_total_batches_seen"]
    cell_outputs[I_STAGE1] = st["cell_outputs"] + build_outputs([], [], (
        f"[restored from {CKPT_DIR}\\stage1_state.json, written {st['written']}: the outputs above are from the "
        f"run that trained stage 1; best stage-1 weights reloaded, not retrained]\n"))
    cell_exec_meta[I_STAGE1] = st["cell_exec_meta"]
    print(f"[runner] stage 1 restored from checkpoint (best val_loss {st['resnet_head_best_val_loss']:.4f}, "
          f"{st['resnet_head_epochs_run']} epochs, trained {st['written']})", flush=True)


def write_stage2_checkpoint(secs):
    save_weights_by_path(ckpt("stage2_final"), NS["resnet_model"].weights)
    ft = NS["resnet_history_ft"]
    state = {"code_hash": CODE_HASH, "written": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": secs,
             "resnet_used_fine_tuning": NS["resnet_used_fine_tuning"],
             "resnet_ft_best_val_loss": NS["resnet_ft_best_val_loss"],
             "history_ft": None if ft is None else hist_to_json(ft),
             "cell_outputs": cell_outputs[I_STAGE2], "cell_exec_meta": cell_exec_meta[I_STAGE2]}
    atomic_write(ckpt("stage2_state.json"), json.dumps(state))
    print(f"[runner] stage-2 checkpoint saved to {CKPT_DIR}\\", flush=True)


# Re-creates the end state of cell 39 (same trainable flags and compile call as the cell), then loads
# the selected final weights. Used only when stage 2 already completed in an earlier run.
STAGE2_RESTORE_CODE = '''
if resnet_used_fine_tuning:
    resnet_base.trainable = True
    for resnet_layer in resnet_base.layers:
        resnet_layer.trainable = (resnet_layer.name.startswith(RESNET_FINE_TUNE_PREFIX)
                                  and not isinstance(resnet_layer, layers.BatchNormalization))
    resnet_model.compile(optimizer=Adam(learning_rate=RESNET_FINE_TUNE_LR), loss="categorical_crossentropy", metrics=["accuracy"])
else:
    resnet_base.trainable = False
    resnet_model.compile(optimizer=Adam(learning_rate=RESNET_HEAD_LR), loss="categorical_crossentropy", metrics=["accuracy"])
'''


def restore_stage2(st):
    NS["resnet_used_fine_tuning"] = st["resnet_used_fine_tuning"]
    NS["resnet_ft_best_val_loss"] = st["resnet_ft_best_val_loss"]
    NS["resnet_history_ft"] = None if st["history_ft"] is None else types.SimpleNamespace(history=st["history_ft"])
    exec(compile(STAGE2_RESTORE_CODE, "<stage-2 restore>", "exec"), NS)
    assign_snapshot(NS["resnet_model"], load_snapshot(ckpt("stage2_final")))
    cell_outputs[I_STAGE2] = st["cell_outputs"] + build_outputs([], [], (
        f"[restored from {CKPT_DIR}\\stage2_state.json, written {st['written']}: the outputs above are from the "
        f"run that trained stage 2; final selected weights reloaded, not retrained]\n"))
    cell_exec_meta[I_STAGE2] = st["cell_exec_meta"]
    print(f"[runner] stage 2 restored from checkpoint (fine-tuning kept: {st['resnet_used_fine_tuning']})", flush=True)


# ----------------------------------------------------------------------------- main
def main():
    os.makedirs(CKPT_DIR, exist_ok=True)
    log_fh = open(LOG_PATH, "a", encoding="utf-8")
    log_fh.write(f"\n===== run started {time.strftime('%Y-%m-%d %H:%M:%S')} pid={os.getpid()} "
                 f"mode={'check' if CHECK_ONLY else 'train'} =====\n")
    sys.stdout = Tee(sys.__stdout__, "stdout", log_fh)
    sys.stderr = Tee(sys.__stderr__, "stderr", log_fh)

    # Never overwrite final ResNet outputs unless this runner created them in an interrupted earlier attempt.
    owned_path = ckpt("outputs_created_by_runner.json")
    owned = set(json.load(open(owned_path))) if os.path.exists(owned_path) else set()
    foreign = [f for f in FINAL_OUTPUTS if os.path.exists(f) and f not in owned]
    if foreign:
        sys.exit(f"[runner] refusing to run: these outputs already exist and were not created by an interrupted "
                 f"run of this script: {foreign}")
    if not CHECK_ONLY:
        atomic_write(owned_path, json.dumps(sorted(set(FINAL_OUTPUTS) | owned)))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.show = _capture_show

    st1 = None if CHECK_ONLY else load_state("stage1_state.json")
    st2 = None if (CHECK_ONLY or st1 is None) else load_state("stage2_state.json")
    print(f"[runner] main.ipynb cells {RESNET_CELLS[0] + 1}-{RESNET_CELLS[-1] + 1} (ResNet50, clean dataset). "
          f"Mode: {'CHECK ONLY (cells 34-37, no training)' if CHECK_ONLY else 'train'}. "
          f"Stage 1: {'restore from checkpoint' if st1 else 'train'}; "
          f"Stage 2: {'restore from checkpoint' if st2 else ('train' if not CHECK_ONLY else 'skip')}.", flush=True)

    for i in RESNET_CELLS:
        if CHECK_ONLY and i >= I_STAGE1:
            break
        if i == I_STAGE1 and st1:
            restore_stage1(st1)
        elif i == I_STAGE2 and st2:
            restore_stage2(st2)
        else:
            secs = run_cell(i, record=not CHECK_ONLY)
            if CHECK_ONLY:
                continue
            if i == I_STAGE1:
                write_stage1_checkpoint(secs)
            elif i == I_STAGE2:
                write_stage2_checkpoint(secs)
        if not CHECK_ONLY:
            save_notebook()

    if CHECK_ONLY:
        test = NS["resnet_test_data"]
        print(f"\n[runner] CHECK OK: dataset={NS['RESNET_BASE_DIR']}, test images={test.samples}, "
              f"class weights={NS['resnet_class_weight']}. Nothing was trained or written except {LOG_PATH}.", flush=True)
        set_status(state="check_ok")
        return
    missing = [f for f in FINAL_OUTPUTS if not os.path.exists(f)]
    assert not missing, f"outputs missing: {missing}"
    set_status(state="done", outputs=FINAL_OUTPUTS)
    print("\n[runner] RESNET50 CLEAN EXPERIMENT COMPLETE. Outputs: " + ", ".join(FINAL_OUTPUTS), flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        try:
            set_status(state="interrupted")
        except Exception:
            pass
        print("\n[runner] interrupted (Ctrl+C). Completed stages are checkpointed; rerun the same command to resume.",
              file=sys.__stdout__, flush=True)
        sys.exit(130)
    except SystemExit:
        raise
    except BaseException:
        traceback.print_exc()
        try:
            set_status(state="error", error=traceback.format_exc()[-2000:])
        except Exception:
            pass
        sys.exit(1)
