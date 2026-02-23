import gzip
import json
import numpy as np
import sys
from pathlib import Path

from sap_rpt_oss import SAP_RPT_OSS_Classifier
from sklearn.metrics import accuracy_score


# -------------------------------------------------------------------
# 1. Resolve project + dataset roots
# -------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

DATASET_ROOT = PROJECT_ROOT / "openml_cc18_dataset"

print(f"Project root : {PROJECT_ROOT}")
print(f"Dataset root : {DATASET_ROOT}")


# -------------------------------------------------------------------
# 2. Discover datasets
# -------------------------------------------------------------------

def find_dataset_dirs(root_dir: Path):
    return sorted(
        d for d in root_dir.iterdir()
        if d.is_dir() and (d / "metadata.json").exists()
    )


dataset_dirs = find_dataset_dirs(DATASET_ROOT)
print(f"Found {len(dataset_dirs)} datasets")


# -------------------------------------------------------------------
# 3. Dataset loader
# -------------------------------------------------------------------

def load_dataset(dataset_dir: Path):

    with gzip.open(dataset_dir / "X.npy.gz", "rb") as f:
        X = np.load(f, allow_pickle=True)

    with gzip.open(dataset_dir / "y.npy.gz", "rb") as f:
        y = np.load(f, allow_pickle=True)

    split_file = None
    for name in ["split_indices.npy.gz", "split_indeces.npy.gz"]:
        candidate = dataset_dir / name
        if candidate.exists():
            split_file = candidate
            break

    if split_file is None:
        raise FileNotFoundError(f"No split file in {dataset_dir}")

    with gzip.open(split_file, "rb") as f:
        splits = np.load(f, allow_pickle=True)

    with open(dataset_dir / "metadata.json", "r") as f:
        metadata = json.load(f)

    return X, y, splits, metadata


# -------------------------------------------------------------------
# 4. Human-readable printing
# -------------------------------------------------------------------

def print_human_readable_result(result: dict):
    print("=" * 50)
    print(f"Dataset: {result['dataset']}")
    print("-" * 50)
    print(
        f"Accuracy (mean ± std): "
        f"{result['mean_accuracy']:.4f} ± {result['std_accuracy']:.4f}"
    )
    print("Model config:")
    for k, v in result["config"].items():
        print(f"  {k}: {v}")
    print("=" * 50 + "\n")


# -------------------------------------------------------------------
# 5. Workload computation / printing
# -------------------------------------------------------------------

N_DATASETS = len(dataset_dirs)

_, _, tmp_splits, _ = load_dataset(dataset_dirs[0])
N_FOLDS = len(tmp_splits)

TOTAL_FOLDS = N_DATASETS * N_FOLDS

print("\n===== Expected SAP-RPT Workload =====")
print(f"Datasets            : {N_DATASETS}")
print(f"Folds per dataset   : {N_FOLDS}")
print(f"Total fold evals    : {TOTAL_FOLDS}")
print("====================================\n")


# -------------------------------------------------------------------
# 6. Run one dataset (fixed config, no tuning)
# -------------------------------------------------------------------

SAP_RPT_CONFIG = {
    "max_context_size": 8192,
    "bagging": 8,
}


def run_dataset(dataset_dir: Path, fold_offset: int):

    X, y, splits, _ = load_dataset(dataset_dir)

    scores = []

# Reasone we are looping: “How stable is this model’s performance across different samples of the same dataset?”
    for fold_id, fold in enumerate(splits):

        global_fold = fold_offset + fold_id + 1

        print(
            f"\n>>> Fold {global_fold}/{TOTAL_FOLDS} "
            f"| Dataset={dataset_dir.name} | Fold={fold_id}"
        )

        if isinstance(fold, dict):
            train_idx, test_idx = fold["train"], fold["test"]
        else:
            train_idx, test_idx = fold

        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]

        # NOTE: For SAP-RPT this is typically "conditioning/indexing" rather than
        # gradient-based training. We do NOT run Optuna or tune per fold.
        model = SAP_RPT_OSS_Classifier(**SAP_RPT_CONFIG)
        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        scores.append(acc)

        print(
            f"Fold {fold_id:02d} | "
            f"train={len(train_idx)}, test={len(test_idx)} | "
            f"test_acc={acc:.4f}"
        )

    return {
        "dataset": dataset_dir.name,
        "mean_accuracy": float(np.mean(scores)),
        "std_accuracy": float(np.std(scores)),
        "model": "SAP-RPT",
        "config": dict(SAP_RPT_CONFIG),
    }


# -------------------------------------------------------------------
# 7. Run benchmark
# -------------------------------------------------------------------

all_results = []
fold_counter = 0

for dataset_dir in dataset_dirs:
    print(f"\nRunning dataset: {dataset_dir.name}")

    try:
        result = run_dataset(dataset_dir, fold_counter)
        fold_counter += N_FOLDS
        all_results.append(result)

        print(
            f"\nDataset summary | "
            f"mean_acc={result['mean_accuracy']:.4f} "
            f"(±{result['std_accuracy']:.4f})"
        )

    except Exception as e:
        print(f"FAILED on {dataset_dir.name}: {e}")


# -------------------------------------------------------------------
# 8. Final summary
# -------------------------------------------------------------------

print("\nFinished benchmarking.")
print(f"Successful datasets: {len(all_results)}\n")

for result in all_results:
    print_human_readable_result(result)
