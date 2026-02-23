import argparse
import subprocess
import sys
import os

env = os.environ.copy()
env["PYTHONPATH"] = os.getcwd()

parser = argparse.ArgumentParser(
    description="Benchmark ICL vs Traditional ML"
)

args = parser.parse_args()

# run randomforest: classification
subprocess.run(
    [
        sys.executable,
        "-m",
        "randomforest_traditional_ml.run_benchmark"
    ],
    env=env,
    check=True
)

subprocess.run(
    [
        sys.executable,
        "-m",
        "tabpfn_client_api.experiment.run_classification"
    ],
    env=env,
    check=True
)

# run sap_rpt: classification
subprocess.run(
    [
        sys.executable,
        "-m",
        "sap_rpt_oss_api.experiment.run_classification"
    ],
    env=env,
    check=True
)

# run tabdpt: classification
subprocess.run(
    [
        sys.executable,
        "-m",
        "tabdpt_api.experiment.run_classification"
    ],
    env=env,
    check=True
)


# run tabicl: classification
subprocess.run(
    [
        sys.executable,
        "-m",
        "tabicl_api.experiment.run_classification"
    ],
    env=env,
    check=True
)


# run xgboost: classification
subprocess.run(
    [
        sys.executable,
        "-m",
        "xgboost_traditional_ml.experiment.run_classification"
    ],
    env=env,
    check=True
)