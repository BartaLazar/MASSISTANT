# Training MASSISTANT models: step-by-step guide

This guide takes you from a raw EI mass spectra dataset to trained and evaluated MASSISTANT models, and shows how to use a trained model for prediction.

**Overview**

| Step | What happens | Notebook | Result |
|---|---|---|---|
| 0 | Set up the environment and add your dataset | | |
| 1 | Clean the dataset | `Code/data_cleaning.ipynb` | `Dataset/Mass_spectra/cleaned_df.csv` |
| 2 | Featurize: turn spectra and SELFIES into training data | `Code/Full_systems/Selfies_Mol/Featurization/selfies_featurization_one_hot.ipynb` | train and test sets (`.pkl`), `selfies_group_dict.json` |
| 3 | Train and evaluate models | `Code/Full_systems/Selfies_Mol/Multitask_Classifier/SELFIES_multitask_tuner.ipynb` | one folder per model in `Multitask_Classifier/Models` |
| 4 | Compare the models | `Code/Full_systems/Selfies_Mol/Multitask_Classifier/Utils/global_summary_creator.ipynb` | `Models/global_summary.csv` |
| 5 | Predict with a trained model | `prediction-preview-1.0` branch | predicted molecules |

Each step uses the output of the previous one, so run them in this order. Open every notebook from its own folder (in JupyterLab, double-click it in the file browser): the notebooks use their folder to find the project files.

---

## 0. Set up

### Environment
The easiest way is the Docker container described in "Docker image for training" in the main README: it contains all the libraries and starts JupyterLab at **http://127.0.0.1:8888/lab?token=MASSISTANT**. The repository folder is shared with the container, so everything the notebooks create (cleaned data, training sets, models) is saved in the repository folder on your computer.

Training is much faster on an NVIDIA GPU. Steps 1, 2 and 4 run fine without one.

### Dataset
You need a dataset of EI mass spectra with the SMILES of each molecule. The published models were trained on the NIST EI mass spectra library, which is commercial and therefore not included.

Put your dataset in the `Dataset` folder as a `.csv` file or a `.pkl` file (a pandas DataFrame). It needs one row per molecule and the same columns as `Dataset/example_data.csv`:

- `Name`, `Form` (molecular formula, for example `C6H14S`), `Mw` (molecular weight), `Cas` (CAS number);
- `mz1` to `mz1000`: the intensity of the spectrum at each m/z value, scaled so the highest peak is 999 (0 where there is no peak);
- `smiles`: the SMILES of the molecule.

See `Dataset/readme.md` for details.

### Settings
The settings used by all steps are in the `.env` file in the root of the repository. The defaults work; the ones you may need to change are explained in the steps below.

| Setting | Default | Meaning |
|---|---|---|
| `MAX_MASS` | 600 | highest m/z value used, and highest molecular weight kept. It is also the number of inputs of the models. |
| `MAX_SELFIES_LENGTH` | 60 | longest SELFIES kept (in SELFIES parts) |
| `ENCODING_BITS` | 35 | number of different SELFIES parts in your dictionary (see step 2) |
| `TEST_SIZE` | 0.2 | share of the molecules kept apart to test the models |
| `X_TRAIN`, `Y_TRAIN`, `X_TEST`, `Y_TEST`, `SMILES_X_TEST`, `SELFIES_X_TEST` | `X_train.pkl`, ... | file names of the training and test sets |

---

## 1. Clean the dataset
Notebook: `Code/data_cleaning.ipynb`

1. At the top of the notebook, set `PATH` to your dataset, relative to the `Code` folder, for example:
   ```python
   PATH = "../Dataset/my_dataset.csv"
   ```
2. Leave `INFER_SMILES = False`. Setting it to `True` looks up missing SMILES online from the name and CAS number with `cirpy`; this takes a very long time on a large dataset.
3. Set `DELETE_AROMATICS = True` only if you want to train a model without aromatic molecules.
4. Run all cells.

The notebook:
- keeps the m/z columns up to `MAX_MASS` and removes the molecules heavier than `MAX_MASS`;
- removes the molecules without a usable SMILES: missing, unreadable, a mixture (`.` in the SMILES), or a SMILES whose formula does not match the `Form` column;
- shows some statistics (distribution of the molecular weights, covariance between the m/z values).

It saves in `Dataset/Mass_spectra`:
- `cleaned_df.csv`: the cleaned dataset, used in the next steps;
- `corrected_df.csv`: all molecules before filtering;
- `invalid_df.csv`: the removed molecules, so you can check why they were removed.

Optional: `Code/Utils/mass_spectra_visualizer.ipynb` shows molecules from `cleaned_df.csv` with their structure and mass spectrum, to check the cleaned data.

**Run this step again every time you use a new or changed dataset.**

---

## 2. Featurize the data
Notebook: `Code/Full_systems/Selfies_Mol/Featurization/selfies_featurization_one_hot.ipynb`

The models learn to go from a mass spectrum to a SELFIES. This step turns both into numbers:
- **input (X)**: the 600 intensities of each spectrum, divided by 999 so they are between 0 and 1;
- **output (y)**: the SELFIES of each molecule, one-hot encoded. Every SELFIES is cut into its parts (for example `[C]`, `[=O]`, `[Ring1]`), and each of the `MAX_SELFIES_LENGTH` positions gets one bit per possible part. Shorter SELFIES are padded with `[nop]`.

1. Check the options at the top of the notebook:
   - `NEW_ORDERED_DICT = True` (default): creates a new SELFIES dictionary from your data, with the parts ordered by how often they occur. Keep this for a new dataset.
   - `NEW_RANDOM_DICT = False`: same, in random order.
   - With both `False`, the existing `selfies_group_dict.json` is used.
   - `NORMALIZE_SPECTRA` must stay `False`.
2. Run all cells.
3. **Set `ENCODING_BITS` in `.env` to the number of entries in the dictionary.** The notebook shows it (`len(selfies_group_dict)`), or count the entries in `selfies_group_dict.json`.

The notebook removes the molecules whose SELFIES is longer than `MAX_SELFIES_LENGTH` and the duplicates, splits the molecules into a train set and a test set (`TEST_SIZE`), and saves in the `Featurization` folder:
- `selfies_group_dict.json`: the SELFIES dictionary (part → position in the encoding);
- `X_train.pkl`, `y_train.pkl`: the training data;
- `X_test.pkl`, `y_test.pkl`, `selfies_X_test.pkl`: the test data and the real SELFIES of the test molecules, used to evaluate the models;
- `one_hot_selfies_encoding.pkl`: the encoding of every SELFIES.

These files can be large. To look inside them, use `Code/Utils/PKL_reader.ipynb`.

---

## 3. Train and evaluate the models
Notebook: `Code/Full_systems/Selfies_Mol/Multitask_Classifier/SELFIES_multitask_tuner.ipynb`

Each model is a DeepChem multitask classifier: a fully connected neural network (PyTorch) with `MAX_MASS` inputs and one output per bit of the SELFIES encoding. It is trained with the training set, then predicts the test set, and the predictions are compared with the real molecules.

The last cell of the notebook starts the training:
```python
DC_multitask_optimizer(rounds=0, training_epochs=50, model_name_="MODEL_NAME", start_round=0, manual_combinations=None, debug=False)
```
**As provided, it trains nothing**: there are no random rounds and no manual combinations. Change it in one of these ways:

- **Train specific models**: define the hyperparameters in `manual_combinations` (the cell above has an example with two models), and use:
  ```python
  DC_multitask_optimizer(rounds=0, training_epochs=50, model_name_="my_model", start_round=0, manual_combinations=manual_combinations)
  ```
  For a single model, put one combination in the list. Each combination sets:
  - `layer_sizes`: the number of neurons of each hidden layer, for example `[3000, 2000]`;
  - `learning_rate`, for example `0.001`;
  - `batch_size`, for example `150`;
  - `dropout`, for example `0.1`.
- **Search hyperparameters at random**: set the number of models to train with `rounds` and leave `manual_combinations=None`:
  ```python
  DC_multitask_optimizer(rounds=20, training_epochs=50, model_name_="my_model", start_round=0)
  ```
  The random values are drawn from: 2 or 3 hidden layers of 1000, 2000, 3000 or 4000 neurons; learning rate 0.0001, 0.001 or 0.01; batch size 50, 100, 150 or 200; dropout 0, 0.1 or 0.2. To change these ranges, edit `create_hyperparameter_combinations` in `Utils/random_combinations.py`.

Other settings:
- `model_name_`: the base name of the models. Each model is named `<model_name_>_<number>`, for example `my_model_1`, `my_model_2`, ... Use a different base name for each experiment.
- `training_epochs`: number of training epochs per model (the published models used 50).
- `start_round`: the number the models start counting from, so a new run does not reuse the names of an earlier one.

For every model, the notebook:
1. trains it and saves it in `Models/<model name>/<model name>_100/` (`100` = 100 % of the training data);
2. evaluates it on the test set;
3. adds a line to `Models/tuning.csv` with its hyperparameters and share of correct predictions.

A model folder contains:
- `<model name>_100_model/`: the trained weights (`checkpoint1.pt` to `checkpoint5.pt`). They can be several GB per model;
- `<model name>_100_parameters.json`: the hyperparameters;
- `selfies_group_dict_<model name>.json`: the SELFIES dictionary of the model (needed to read its predictions);
- `<model name>_100_evaluation.json` and `<model name>_100_summary.txt`: the results on the test set;
- `<model name>_100_predictions.csv`: every prediction next to the real molecule;
- `.done`: written when training and evaluation finished successfully.

**If the training stops** (for example because the computer was turned off), run the cell again: models that already have a `.done` marker are skipped, and unfinished models are trained again from the start.

### How the models are evaluated
- **Correct predictions**: share of test molecules predicted exactly.
- **Tanimoto similarity of at least 1, 0.9 or 0.6**: share of predictions whose Morgan fingerprint is identical or very similar to the real molecule.
- **Fingerprint and SELFIES similarity**: average similarity between the predicted and the real molecules.
- **True and false positives**: share of correctly and wrongly predicted bits of the encoding.

---

## 4. Compare the models
Notebook: `Code/Full_systems/Selfies_Mol/Multitask_Classifier/Utils/global_summary_creator.ipynb`

Run all cells. The notebook collects the hyperparameters and results of every finished model (every model with a `.done` marker) in `Models/global_summary.csv`, one line per model, so you can compare them and choose the best one. Run it again after training new models.

---

## 5. Predict with a trained model
The prediction notebook is on the [`prediction-preview-1.0`](https://github.com/BartaLazar/MASSISTANT/tree/prediction-preview-1.0) branch. There, each model has a simpler folder layout. To use a model you trained:

1. Get the `prediction-preview-1.0` branch (for example `git checkout prediction-preview-1.0`, or download it from GitHub).
2. Create the folder `Models/<model name>/` and copy into it the **content** of your model's `<model name>/<model name>_100/` folder:
   ```
   Models/my_model_1/
   ├── my_model_1_100_parameters.json
   ├── selfies_group_dict_my_model_1.json
   └── my_model_1_100_model/
       └── checkpoint1.pt ... checkpoint5.pt
   ```
3. Use the same `MAX_MASS` in `.env` as during training (600 by default).
4. In `predict_from_selfies.ipynb`, set `MODEL_NAME = 'my_model_1'` and `SPECTRA_FILE` to your JCAMP-DX (`.jdx`) file in `Jcamp_spectra`, then run all cells.

See the README on that branch for details.
