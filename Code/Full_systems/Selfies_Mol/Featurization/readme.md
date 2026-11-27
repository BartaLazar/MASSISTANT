# Code/Full_systems/Selfies_Mol/Featurization folder

Turns the cleaned dataset into the numerical data the models are trained on: the mass spectra become the input (X) and the SELFIES of each molecule, one-hot encoded, become the output (y). **Run this step after `Code/data_cleaning.ipynb` and before training the models.**

## Files
- `selfies_featurization_one_hot.ipynb`: run it from this folder. It:
  1. reads `Dataset/Mass_spectra/cleaned_df.csv` and converts each SMILES to SELFIES;
  2. builds (or reads) the dictionary of SELFIES parts, `selfies_group_dict.json`;
  3. removes the molecules whose SELFIES is longer than `MAX_SELFIES_LENGTH` (60, from `.env`);
  4. one-hot encodes each SELFIES: one position per SELFIES part, `MAX_SELFIES_LENGTH` positions in total (`one_hot_selfies_encoding.pkl`);
  5. scales the spectra intensities to 0-1 (divided by 999) and splits the data into a train set and a test set (`TEST_SIZE`, 20 % by default);
  6. saves, in this folder, the files read by the training code: `X_train.pkl`, `y_train.pkl`, `X_test.pkl`, `y_test.pkl` and `selfies_X_test.pkl` (the SELFIES of the test molecules, used for evaluation). The file names are set in `.env`.

  Options at the top of the notebook: `NEW_ORDERED_DICT` creates a new dictionary that only contains the SELFIES parts present in your data, ordered by how often they occur; `NEW_RANDOM_DICT` does the same in random order; `NORMALIZE_SPECTRA` must stay `False`.
- `selfies_group_dict.json`: the index of every SELFIES part in the one-hot encoding (for example `"[C]": 0`). It is created by the notebook (or can be written by hand). The training code copies it into each model folder, because a model can only be used with the dictionary it was trained with.

The generated `.pkl` files are not part of the repository: they are created when you run the notebook with your own dataset.
