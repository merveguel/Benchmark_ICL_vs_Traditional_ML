import gzip
import json
import numpy as np
import sys
from pathlib import Path

import optuna
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


# -------------------------------------------------------------------
# 1. Resolve project + dataset roots
# -------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

DATASET_ROOT = PROJECT_ROOT / "openml_cc18_dataset"

print(f"Project root : {PROJECT_ROOT}")
print(f"Dataset root : {DATASET_ROOT}")


# -------------------------------------------------------------------
# 2. Dataset discovery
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
# 4. Optuna objective (validation only)
# -------------------------------------------------------------------

def optuna_objective(trial, X_train, y_train):

    params = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 300),
        "max_depth": trial.suggest_int("max_depth", 3, 20),
        "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        "random_state": 0,
        "n_jobs": -1,
    }

    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.2,
        random_state=0,
        stratify=y_train if len(np.unique(y_train)) > 1 else None,
    )

    model = RandomForestClassifier(**params)
    model.fit(X_tr, y_tr)

    return accuracy_score(y_val, model.predict(X_val))


# -------------------------------------------------------------------
# 5. Human-readable printing
# -------------------------------------------------------------------

def print_human_readable_result(result: dict):
    params = result["best_params_per_fold"]

    def summarize(key):
        values = [p[key] for p in params]
        return {
            "median": int(np.median(values)),
            "min": int(np.min(values)),
            "max": int(np.max(values)),
        }

    ne = summarize("n_estimators")
    md = summarize("max_depth")
    msl = summarize("min_samples_leaf")

    print("=" * 50)
    print(f"Dataset: {result['dataset']}")
    print("-" * 50)
    print(
        f"Accuracy (mean ± std): "
        f"{result['mean_accuracy']:.4f} ± {result['std_accuracy']:.4f}"
    )
    print("\nBest hyperparameters per fold (summary):")
    print(
        f"  n_estimators      : "
        f"median={ne['median']}  "
        f"(range {ne['min']}–{ne['max']})"
    )
    print(
        f"  max_depth         : "
        f"median={md['median']}  "
        f"(range {md['min']}–{md['max']})"
    )
    print(
        f"  min_samples_leaf  : "
        f"median={msl['median']}  "
        f"(range {msl['min']}–{msl['max']})"
    )
    print("=" * 50 + "\n")


# -------------------------------------------------------------------
# 6. Workload computation / printing
# -------------------------------------------------------------------

N_DATASETS = len(dataset_dirs)
N_TRIALS = 30

_, _, tmp_splits, _ = load_dataset(dataset_dirs[0])
N_FOLDS = len(tmp_splits)

TOTAL_TRIAL_SETS = N_DATASETS * N_FOLDS
TOTAL_TRIALS = TOTAL_TRIAL_SETS * N_TRIALS

print("\n===== Expected Optuna Workload =====")
print(f"Datasets            : {N_DATASETS}")
print(f"Folds per dataset   : {N_FOLDS}")
print(f"Trial sets (×30)    : {TOTAL_TRIAL_SETS}")
print(f"Total trials        : {TOTAL_TRIALS}")
print("===================================\n")


# -------------------------------------------------------------------
# 7. Run one dataset
# -------------------------------------------------------------------

def run_dataset(dataset_dir: Path, trial_set_offset: int):

    X, y, splits, _ = load_dataset(dataset_dir)

    scores = []
    best_params_per_fold = []

    for fold_id, fold in enumerate(splits):

        global_trial_set = trial_set_offset + fold_id + 1

        print(
            f"\n>>> Trial set {global_trial_set}/{TOTAL_TRIAL_SETS} "
            f"| Dataset={dataset_dir.name} | Fold={fold_id}"
        )

        if isinstance(fold, dict):
            train_idx, test_idx = fold["train"], fold["test"]
        else:
            train_idx, test_idx = fold

        X_train, y_train = X[train_idx], y[train_idx]
        X_test, y_test = X[test_idx], y[test_idx]

        study = optuna.create_study(direction="maximize")
        study.optimize(
            lambda t: optuna_objective(t, X_train, y_train),
            n_trials=N_TRIALS,
            show_progress_bar=False,
        )

        best_params = study.best_params | {"random_state": 0, "n_jobs": -1}
        best_params_per_fold.append(best_params)

        model = RandomForestClassifier(**best_params)
        model.fit(X_train, y_train)

        test_acc = accuracy_score(y_test, model.predict(X_test))
        scores.append(test_acc)

        bp = study.best_params
        print(
            f"Fold {fold_id:02d} | "
            f"train={len(train_idx)}, test={len(test_idx)} | "
            f"val={study.best_value:.4f} | "
            f"test={test_acc:.4f} | "
            f"n_est={bp['n_estimators']} | "
            f"depth={bp['max_depth']} | "
            f"leaf={bp['min_samples_leaf']}"
        )

    return {
        "dataset": dataset_dir.name,
        "mean_accuracy": float(np.mean(scores)),
        "std_accuracy": float(np.std(scores)),
        "best_params_per_fold": best_params_per_fold,
    }


# -------------------------------------------------------------------
# 8. Run benchmark
# -------------------------------------------------------------------

all_results = []
trial_set_counter = 0

for dataset_dir in dataset_dirs:
    print(f"\nRunning dataset: {dataset_dir.name}")

    try:
        result = run_dataset(dataset_dir, trial_set_counter)
        trial_set_counter += N_FOLDS
        all_results.append(result)

        print(
            f"\nDataset summary | "
            f"mean_acc={result['mean_accuracy']:.4f} "
            f"(±{result['std_accuracy']:.4f})"
        )

    except Exception as e:
        print(f"FAILED on {dataset_dir.name}: {e}")


# -------------------------------------------------------------------
# 9. Final summary
# -------------------------------------------------------------------

print("\nFinished benchmarking.")
print(f"Successful datasets: {len(all_results)}")

for result in all_results:
    print_human_readable_result(result)
