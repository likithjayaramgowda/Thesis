"""Build corrected result tables from existing CSVs and rerun the best-model ranking. Runs no model.

Reads results/corrected/yolo_onnx_validation.csv (written by scripts/validate_yolo_onnx.py).
Usage (from the repository root):  python scripts/build_corrected_tables.py
Requires: pandas, numpy. Writes only to results/corrected/. See docs/ERRATA.md for the findings.
"""
import sys
from pathlib import Path

import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, "local_inference")
from compare_results import build_best_models, build_cnn_master, build_yolo_master  # noqa: E402

LOCAL = Path("results/tables")
COLAB = Path("results/Colab_results/results/tables")
OUT = Path("results/corrected")
KEY = ["dataset", "model", "format"]
PROXY = "cpu_time_proxy_wh_per_1000"
PUBLISHED, CLEAN = "published test split", "clean subset"

# (task, dataset): (test samples, source images, where the count is recorded)
NB01 = "notebook 01 statistics cell output"
CNN_N = "results/tables/cnn_cpu_inference.csv num_samples"
SIZES = {
    ("classification", "NEU-DET"): (805, 233, f"{CNN_N}; source images: {NB01}"),
    ("classification", "DAGM"): (766, 766, CNN_N),
    ("classification", "KSDD2"): (501, 501, CNN_N),
    ("detection", "NEU-DET"): (233, 233, NB01),
    ("detection", "DAGM"): (766, 766, "docs/ERRATA.md finding 4 (notebook 02 test run)"),
    ("detection", "KSDD2"): (503, 503, NB01),
}


def clean_rows(task):
    df = pd.read_csv(OUT / "ksdd2_clean_rescore.csv")
    return df[(df.task == task) & (df.subset == "clean")]


def accuracy_table(task, published, columns, clean_format):
    """Published rows for NEU-DET and DAGM; clean-subset rows replace the published KSDD2 rows."""
    pub = published[published.dataset != "KSDD2"][["dataset", "model", *columns]].copy()
    pub["format"], pub["evaluation_set"] = "pytorch", PUBLISHED
    pub["n_samples"] = [SIZES[(task, d)][0] for d in pub.dataset]
    pub["n_source_images"] = [SIZES[(task, d)][1] for d in pub.dataset]
    pub["size_source"] = [SIZES[(task, d)][2] for d in pub.dataset]

    cl = clean_rows(task)
    new = pd.DataFrame({"dataset": "KSDD2", "model": cl.model, "format": clean_format,
                        "evaluation_set": CLEAN, "n_samples": cl.n_images.astype(int),
                        "n_source_images": cl.n_images.astype(int), "n_defective": cl.n_defective.astype(int),
                        "size_source": "results/corrected/ksdd2_clean_rescore.csv"})
    source_cols = {"test_accuracy": "accuracy", "test_f1_macro": "f1_macro"}
    for col in columns:
        if col == "num_classes":
            new[col] = 2
        elif col == "f1":
            new[col] = (2 * cl.precision * cl.recall / (cl.precision + cl.recall)).round(4)
        else:
            new[col] = cl[source_cols.get(col, col)].to_numpy()
    if task == "classification":
        for col in ["accuracy_ci95_low", "accuracy_ci95_high", "defective_recall",
                    "defective_recall_ci95_low", "defective_recall_ci95_high"]:
            new[col] = cl[col].to_numpy()
    new["published_test_size_replaced"] = SIZES[(task, "KSDD2")][0]
    out = pd.concat([pub, new], ignore_index=True)
    for col in ["n_defective", "published_test_size_replaced"]:
        out[col] = out[col].astype("Int64")
    front = ["dataset", "model", "format", "evaluation_set", "n_samples", "n_source_images"]
    return out[front + [c for c in out.columns if c not in front]]


def model_from_path(path):
    stem = path.replace("\\", "/").rsplit("/", 1)[-1].rsplit(".", 1)[0]
    stem = stem.removesuffix("_int8").removesuffix("_best")
    return stem.split("_", 1)[1]


def is_yolo_tflite(df, yolo):
    return yolo & df.format.str.startswith("tflite")


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    # ---- accuracy tables ----
    cnn_pub = pd.read_csv(COLAB / "TABLE_CNN_ClassificationBenchmark_All.csv")
    yolo_pub = pd.read_csv(COLAB / "yolo_test_results.csv")
    cls = accuracy_table("classification", cnn_pub, ["num_classes", "test_accuracy", "test_f1_macro"],
                         "onnx_fp32")
    det = accuracy_table("detection", yolo_pub, ["map50", "map50_95", "precision", "recall", "f1"], "pytorch")
    cls.to_csv(OUT / "accuracy_classification.csv", index=False)
    det.to_csv(OUT / "accuracy_detection.csv", index=False)

    # ---- latency and CPU-time proxy ----
    perf = pd.read_csv(LOCAL / "performance_all_models.csv")
    energy = pd.read_csv(LOCAL / "energy_estimation.csv").rename(columns={"wh_per_1000": PROXY})
    for df in (perf, energy):
        df["format"] = df.format.replace({"onnx": "onnx_fp32"})
    n_removed = int(is_yolo_tflite(perf, perf.type == "yolo").sum())
    perf = perf[~is_yolo_tflite(perf, perf.type == "yolo")].copy()
    energy = energy[~is_yolo_tflite(energy, energy.type == "yolo")].copy()
    end_to_end = (perf.type == "yolo") & (perf.format == "pytorch")
    model_only = perf.format.str.startswith(("onnx", "tflite"))
    assert (end_to_end ^ model_only).all(), "every row needs exactly one timing scope"
    perf["timing_scope"] = end_to_end.map({True: "end_to_end", False: "model_only"})
    latency = perf.merge(energy[KEY + ["type", PROXY, "avg_cpu_pct"]], on=KEY + ["type"],
                         how="left", validate="one_to_one")
    latency = latency[["type", *KEY, "timing_scope", "status", "mean_ms", "std_ms", "p50_ms", "p95_ms",
                       "fps", "load_ms", "size_mb", PROXY, "avg_cpu_pct", "error"]]
    latency.to_csv(OUT / "latency.csv", index=False)

    # ---- local YOLO accuracy with fixed keys (conf 0.25: kept for reference, not ranked) ----
    local_yolo = pd.read_csv(LOCAL / "yolo_cpu_inference.csv")
    local_yolo["format"] = local_yolo.format.replace({"onnx": "onnx_fp32"})
    derived = local_yolo.model_path.map(model_from_path)
    wrong = local_yolo.model == "int8"
    assert (derived[~wrong] == local_yolo.model[~wrong]).all()
    local_yolo.loc[wrong, "model"] = derived[wrong]
    local_yolo = local_yolo[~is_yolo_tflite(local_yolo, local_yolo.model.notna())]
    local_yolo = local_yolo[local_yolo.dataset != "KSDD2"].copy()
    assert not local_yolo.duplicated(KEY).any()
    local_yolo["setting"] = "conf=0.25 iou=0.45 (ERRATA finding 2); not used for ranking"
    local_yolo.to_csv(OUT / "yolo_local_conf025.csv", index=False)

    # ---- ranking inputs: only accuracy measured for that exact format ----
    yolo_cols = ["dataset", "model", "format", "map50", "evaluation_set", "n_samples"]
    onnx = pd.read_csv(OUT / "yolo_onnx_validation.csv").rename(
        columns={"onnx_fp32_map50": "map50", "n_images": "n_samples"})
    onnx["format"] = "onnx_fp32"
    yolo_acc = pd.concat([det[yolo_cols], onnx[yolo_cols]], ignore_index=True)
    local_cnn = pd.read_csv(LOCAL / "cnn_cpu_inference.csv")
    local_cnn = local_cnn[local_cnn.status == "ok"]
    other = local_cnn[local_cnn.dataset != "KSDD2"].rename(columns={"num_samples": "n_samples"})
    other = other[["dataset", "model", "format", "accuracy", "f1_macro", "n_samples"]].copy()
    other["evaluation_set"] = PUBLISHED
    # The local FP32 runs must agree with the published values before they stand in for them.
    check = other[other.format == "pytorch"].merge(cnn_pub, on=["dataset", "model"])
    assert len(check) == 6 and (check.accuracy == check.test_accuracy).all()
    assert (check.f1_macro == check.test_f1_macro).all()
    k = cls[cls.evaluation_set == CLEAN].rename(columns={"test_accuracy": "accuracy",
                                                         "test_f1_macro": "f1_macro"})
    cnn_acc = pd.concat([other, k[other.columns]], ignore_index=True)

    excluded = []
    for pipeline, ranked, local in (("yolo", yolo_acc, pd.read_csv(LOCAL / "yolo_cpu_inference.csv")),
                                    ("cnn", cnn_acc, local_cnn)):
        rows = latency[latency.type == pipeline]
        missing = rows.merge(ranked[KEY], on=KEY, how="left", indicator=True)
        for r in missing[missing._merge == "left_only"].itertuples():
            if r.dataset == "KSDD2":
                reason = "no clean-subset accuracy for this format"
            else:
                reason = "only measured at conf 0.25 (ERRATA finding 2)"
            excluded.append({"pipeline": pipeline, "dataset": r.dataset, "model": r.model,
                             "format": r.format, "reason": reason})
    excluded = pd.DataFrame(excluded)
    excluded.to_csv(OUT / "ranking_excluded.csv", index=False)

    # ---- rerun the unchanged ranking logic from local_inference/compare_results.py ----
    perf_in = perf.copy()
    energy_in = energy.rename(columns={PROXY: "wh_per_1000"})  # name the ranking code expects
    yolo_master = build_yolo_master(yolo_acc, perf_in, energy_in)
    cnn_master = build_cnn_master(cnn_acc, perf_in, energy_in)
    # YOLO is ranked once per timing scope: end-to-end and model-only latencies are not comparable.
    scope = yolo_master.format.map({"pytorch": "end_to_end", "onnx_fp32": "model_only"})
    assert scope.notna().all()
    parts = [build_best_models(yolo_master[scope == s], None) for s in ("end_to_end", "model_only")]
    parts.append(build_best_models(None, cnn_master))
    best = pd.concat(parts, ignore_index=True).rename(columns={"wh_per_1000": PROXY})

    info = pd.concat([yolo_master.assign(pipeline="yolo", group=scope),
                      cnn_master.assign(pipeline="cnn", group="all")])
    best = best.merge(info[["pipeline", *KEY, "evaluation_set", "n_samples"]], on=["pipeline", *KEY])
    best = best.merge(latency[["type", *KEY, "timing_scope"]].rename(columns={"type": "pipeline"}),
                      on=["pipeline", *KEY], how="left")
    best["group"] = best.timing_scope.where(best.pipeline == "yolo", "all")
    n_candidates = info.groupby(["pipeline", "group", "dataset"]).size().rename("n_candidates").reset_index()
    best = best.merge(n_candidates, on=["pipeline", "group", "dataset"])
    best["n_samples"] = best.n_samples.astype(int)
    best = best[["pipeline", *KEY, "evaluation_set", "n_samples", "n_candidates", "map50", "accuracy",
                 "latency_ms", "fps", "timing_scope", PROXY, "score"]]
    best.to_csv(OUT / "best_models.csv", index=False)

    write_readme(n_removed, int(wrong.sum()), len(excluded))
    print(best.to_string(index=False, na_rep="-"))


def write_readme(n_removed, n_renamed, n_excluded):
    """Add or replace one marked section; the rest of the README is left as it is."""
    start, end = "<!-- corrected-tables:start -->", "<!-- corrected-tables:end -->"
    section = f"""{start}
## Corrected tables and ranking

Written by `scripts/build_corrected_tables.py` from existing CSVs; that script runs no model. Findings refer to `docs/ERRATA.md`.

- `accuracy_classification.csv`: NEU-DET and DAGM keep the published test-split values from `TABLE_CNN_ClassificationBenchmark_All.csv` (PyTorch).
- `accuracy_detection.csv`: NEU-DET and DAGM keep the published test-split values from `yolo_test_results.csv` (PyTorch).
- Both accuracy tables: the published KSDD2 rows are replaced by `ksdd2_clean_rescore.csv` rows labelled "clean subset" (classifiers ONNX FP32, detectors PyTorch).
- Both accuracy tables: test-set sizes added with the source of each count; NEU-DET classification has 805 samples from 233 images.
- KSDD2 detection `f1` on the clean subset is calculated here from precision and recall.
- `latency.csv`: built from `performance_all_models.csv`, with `timing_scope` = `end_to_end` (YOLO PyTorch) or `model_only` (ONNX, TFLite); do not compare across scopes (finding 7).
- `latency.csv`: {n_removed} YOLO TFLite rows removed because they timed the wrong file (finding 1).
- `latency.csv`: energy is named `cpu_time_proxy_wh_per_1000`; it is a CPU-time proxy, not a power measurement, and depends on thread count (finding 6).
- `latency.csv`: failed ONNX INT8 timings stay as `error` rows with no latency (finding 5).
- Format key `onnx` is normalised to `onnx_fp32` (finding 8).
- `yolo_local_conf025.csv`: {n_renamed} model names written as `int8` (DAGM and KSDD2) are re-derived from `model_path`.
- `yolo_local_conf025.csv`: KSDD2 rows are then left out, because KSDD2 accuracy comes only from the clean-subset re-score.
- `yolo_local_conf025.csv`: YOLO TFLite rows removed; the values use a 0.25 confidence cut and are not ranked (finding 2).
- Ranking input: a row is ranked only if its accuracy was measured in that format; {n_excluded} latency rows are left out and listed in `ranking_excluded.csv`.
- `yolo_onnx_validation.csv`: YOLO ONNX FP32 exports and `.pt` weights validated under identical settings (conf 0.001, iou 0.7) by `scripts/validate_yolo_onnx.py`; this step runs models, accuracy only.
- Ranking input: YOLO ONNX FP32 rows are added with the mAP@50 from `yolo_onnx_validation.csv`; PyTorch rows keep the values in `accuracy_detection.csv`.
- `best_models.csv`: YOLO is ranked separately for `end_to_end` (PyTorch) and `model_only` (ONNX FP32), so it does not pick between the two formats; that needs comparable timing.
- Ranking input: the PyTorch values rerun in `yolo_onnx_validation.csv` can differ from the published ones; compare ONNX only with the PyTorch column in the same file.
- Ranking input: NEU-DET and DAGM classifier formats other than PyTorch use `results/tables/cnn_cpu_inference.csv`, whose PyTorch rows match the published values.
- Ranking input: KSDD2 classifier candidates are ONNX FP32 only.
- `best_models.csv`: scoring weights and min-max scaling are those of `local_inference/compare_results.py`, which was not changed; scaling is pooled over all datasets.
- `best_models.csv`: classifier ranking mixes ONNX Runtime and TFLite, which used different thread counts (finding 6).
- `best_models.csv`: KSDD2 rows rest on small clean subsets and should not be used to prefer one model.
- NEU-DET results cover 5 of its 6 classes (finding 3).
{end}"""
    path = OUT / "README.md"
    text = path.read_text() if path.exists() else ""
    if start in text:
        text = text[:text.index(start)] + section + text[text.index(end) + len(end):]
    else:
        text = text.rstrip("\n") + "\n\n" + section + "\n"
    path.write_text(text)


if __name__ == "__main__":
    main()
