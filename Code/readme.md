# Code folder

This folder contains all the code to prepare a mass spectra dataset and to train and evaluate the MASSISTANT models. Prediction with trained models is shown on the [`prediction-preview-1.0`](https://github.com/BartaLazar/MASSISTANT/tree/prediction-preview-1.0) branch.

## Workflow
Run the steps in this order. Each step uses the output of the previous one.

| Step | Notebook | Input | Output |
|---|---|---|---|
| 1. Clean the dataset | `data_cleaning.ipynb` (this folder) | your raw dataset (`.csv` or `.pkl`) | `Dataset/Mass_spectra/cleaned_df.csv` |
| 2. Featurize the SELFIES | `Full_systems/Selfies_Mol/Featurization/selfies_featurization_one_hot.ipynb` | `cleaned_df.csv` | train and test sets (`.pkl`) and `selfies_group_dict.json` in the `Featurization` folder |
| 3. Train and evaluate | `Full_systems/Selfies_Mol/Multitask_Classifier/SELFIES_multitask_tuner.ipynb` | the train and test sets | one folder per model in `Multitask_Classifier/Models` |
| 4. Compare the models | `Full_systems/Selfies_Mol/Multitask_Classifier/Utils/global_summary_creator.ipynb` | the model folders | `Models/global_summary.csv` |

The settings shared by all steps (maximum mass, test set size, file names, ...) are in the `.env` file in the root of the repository.

## Files and folders
- `data_cleaning.ipynb`: cleans a raw mass spectra dataset. **Run it every time you use a new dataset, before anything else.** Set `PATH` at the top of the notebook to your dataset (`.csv` or `.pkl`, see `Dataset/example_data.csv` for the format) and run it from this folder. It:
  - keeps the m/z columns up to `MAX_MASS` (600, from `.env`) and removes the molecules heavier than `MAX_MASS`;
  - removes the molecules without a usable SMILES: missing, unreadable, a mixture (`.` in the SMILES), or a SMILES whose formula does not match the `Form` column;
  - optionally looks up missing SMILES from the name or CAS number online with `cirpy` (`INFER_SMILES`, slow) and removes aromatic molecules (`DELETE_AROMATICS`);
  - saves `cleaned_df.csv` (used by the next steps), `corrected_df.csv` and `invalid_df.csv` (the rejected rows) in `Dataset/Mass_spectra`.
- `Full_systems/`: the featurization and model code (see the readme files in its subfolders).
- `Utils/`: general helper functions and small tools used by all notebooks.
