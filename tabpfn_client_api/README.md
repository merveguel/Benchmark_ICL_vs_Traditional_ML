
this folder is based on https://github.com/PriorLabs/tabpfn-client
(consumption) -> this folder aims to use the TabPFN model installed via pip from the official GitHub repository

The API Token is currently retrieved from: https://ux.priorlabs.ai/predict


folders in-order of execution:
(1) data -> fetch and split sample data (classification -> breast_cancer; regression -> diabetes)

(2) models -> create model and train

(3) evaluation -> compute metrics 

TO BE REVIEWED - NOT UPDATED!!!
(4) experiment -> orchestration
-- classification -> Given these medical measurements, which class does this patient belong to?
--- 96 out of 100 patients were classified into malignant (1) or benign (0)
-- regression -> Given these medical measurements, what numerical outcome should I expect? 
--- MSE = 2966.02 RMSE ≈ 54.5
--- Lower is better
--- The standard deviation of the target values in this dataset is roughly 75–80 (predicting the same value (the mean of y_train) for every patient).
--- Predicting the mean for everyone gives an RMSE ≈ 75
--- Your model gives RMSE ≈ 54.5
--- That means: The model is substantially better than a naive “average patient” guess, but far from perfect.
--- This is why we call it moderate performance.

(5) persistence -> store model locally




python -m experiment.run_classification
python -m experiment.run_regression