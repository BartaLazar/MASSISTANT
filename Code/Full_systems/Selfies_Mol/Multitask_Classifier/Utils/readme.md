# Code/Full_systems/Selfies_Mol/Multitask_Classifier/Utils folder

The code behind the training notebooks: training, evaluation, hyperparameter tuning and the summary of all models.

## Files
- `SELFIES_DC_multitask.py`: all functions to train, evaluate and tune the multitask classifier, used by `SELFIES_multitask_tuner.ipynb`:
  - `DC_multitask_optimizer`: the main function. Loads the train and test sets from the `Featurization` folder, creates the hyperparameter combinations and trains and evaluates one model per combination (random search). Results are added to `Models/tuning.csv`.
  - `DC_multitask_fit`: trains one model and saves it in its own folder in `Models`, together with its hyperparameters (`_parameters.json`), its SELFIES dictionary and a summary file (`_summary.txt`).
  - `DC_multitask_evaluate`, `DC_multitask_predict`, `eval_results`, `eval_model`: predict the test set and measure the results: correct and false bits of the encoding, share of exactly correct molecules, Tanimoto (fingerprint) similarity and SELFIES similarity. The results are saved in `_evaluation.json`, `_predictions.csv` and `_summary.txt`, and a `.done` marker is written when everything succeeded.
- `random_combinations.py`: creates the hyperparameter combinations for the random search. The possible values are set at the top of `create_hyperparameter_combinations`: 2 or 3 hidden layers of 1000 to 4000 neurons, learning rate 0.0001, 0.001 or 0.01, batch size 50 to 200 and dropout 0, 0.1 or 0.2. Change them there to search other values.
- `progress_callback.py`: `ProgressBarCallback` shows a progress bar (epochs and steps) during training.
- `global_summary_creator.ipynb`: collects the results of every finished model in `Models` (models with a `.done` marker) into one table, `Models/global_summary.csv`, to compare them. **Run it after training models.**
