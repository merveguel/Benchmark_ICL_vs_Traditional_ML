import argparse
import subprocess
import sys
import os

env = os.environ.copy()
env["PYTHONPATH"] = os.getcwd()

parser = argparse.ArgumentParser(
    description="Benchmark ICL vs Traditional ML"
)

parser.add_argument(
    "-c", "--classification",
    action="store_true",
    help="Run classification experiments only"
)

parser.add_argument(
    "-r", "--regression",
    action="store_true",
    help="Run regression experiments only"
)

args = parser.parse_args()

run_classification = args.classification or not args.regression
run_regression = args.regression or not args.classification

if run_classification:
    print("#### CLASSIFICATION ####")

    # run tabpfn: classification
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

    # run randomforest: classification
    subprocess.run(
        [
            sys.executable,
            "-m",
            "randomforest_traditional_ml.experiment.run_classification"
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

if run_regression:
    print("#### REGRESSION ####")

    # run tabpfn: regression
    subprocess.run(
        [
            sys.executable,
            "-m",
            "tabpfn_client_api.experiment.run_regression"
        ],
        env=env,
        check=True
    )

    # run sap_rpt: regression
    subprocess.run(
        [
            sys.executable,
            "-m",
            "sap_rpt_oss_api.experiment.run_regression"
        ],
        env=env,
        check=True
    )

    # run tabdpt: regression
    subprocess.run(
        [
            sys.executable,
            "-m",
            "tabdpt_api.experiment.run_regression"
        ],
        env=env,
        check=True
    )

    # run randomforest: regression
    subprocess.run(
        [
            sys.executable,
            "-m",
            "randomforest_traditional_ml.experiment.run_regression"
        ],
        env=env,
        check=True
    )

    # run xgboost: regression
    subprocess.run(
        [
            sys.executable,
            "-m",
            "xgboost_traditional_ml.experiment.run_regression"
        ],
        env=env,
        check=True
    )