# Code/Full_systems/Selfies_Mol/Multitask_Classifier folder

Trains and evaluates the MASSISTANT models. A model is a DeepChem multitask classifier (a fully connected neural network in PyTorch): it receives a mass spectrum (600 intensities) and predicts, for every position of the SELFIES, which SELFIES part is there. Put together, these parts give the predicted molecule.

**Before training**, run `Code/data_cleaning.ipynb` and then `Featurization/selfies_featurization_one_hot.ipynb`: the training uses the train and test sets they create.

## Files and folders
- `SELFIES_multitask_tuner.ipynb`: **the notebook to train models.** It calls `DC_multitask_optimizer` (in `Utils/SELFIES_DC_multitask.py`), which:
  - creates a series of hyperparameter combinations (number and size of the hidden layers, learning rate, batch size, dropout), randomly (`rounds`) and/or given by you (`manual_combinations`);
  - trains one model per combination for `training_epochs` epochs and evaluates it on the test set;
  - saves each model as `<model name>_<round>` in the `Models` folder, and adds one line per model to `Models/tuning.csv` (hyperparameters, share of correct predictions, start and end time).

  Models that were already trained successfully (with a `.done` marker) are skipped, so an interrupted run can be restarted.
- `SELFIES_multitask.ipynb`: an experimental notebook to try out training and evaluation step by step on (a subset of) the data. Not needed for the normal workflow.
- `Models/`: the trained models and their results (see its readme).
- `Utils/`: the training, evaluation and tuning code used by the notebooks (see its readme).

Training is much faster on an NVIDIA GPU; see "Docker image for training" in the main README.
