import subprocess
import sys
import os

env = os.environ.copy()
env["PYTHONPATH"] = os.getcwd()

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

# run traditional: classification
subprocess.run(
    [
        sys.executable,
        "-m",
        "traditional.experiment.run_classification"
    ],
    env=env,
    check=True
)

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

# run traditional: regression
subprocess.run(
    [
        sys.executable,
        "-m",
        "traditional.experiment.run_regression"
    ],
    env=env,
    check=True
)