
sap_rpt_github -> SAP-RPT-OSS github
huggingface -> SAP-RPT huggingface endpoint
traditional -> Traditional ML

source .venv/bin/activate

EITHER

python main.py

OR

pip install -e . --> Install this directory as a Python package, but don’t copy the code — link to it.

python -m tabpfn_client_api.experiment.run_classification
python -m sap_rpt_oss_api.experiment.run_classification