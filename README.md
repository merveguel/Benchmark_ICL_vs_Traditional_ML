
sap_rpt_github -> SAP-RPT-OSS github
huggingface -> SAP-RPT huggingface endpoint
traditional -> Traditional ML

deactivate

rm -rf .venv
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

Imports
TabDPT is installed from its TabDPT folder as editable package -> python -m pip install -e .
pip install XXX
pip install git+https://github.com/SAP-samples/sap-rpt-1-oss


EITHER

python main.py
python main.py -c -> ONLY FOR CLASSIFICATION
python main.py -r -> ONLY FOR REGRESSION

OR

pip install -e . --> Install this directory as a Python package, but don’t copy the code — link to it.

python -m tabpfn_client_api.experiment.run_classification
python -m sap_rpt_oss_api.experiment.run_classification

04.01.2025
- optuna and optuna dashboard both are imported
