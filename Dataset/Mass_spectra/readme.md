# Dataset/Mass_spectra folder

The output of `Code/data_cleaning.ipynb`. The files are created when you run the notebook with your dataset; they are not part of the repository.

## Files (created by the cleaning notebook)
- `cleaned_df.csv`: **the cleaned dataset used by all next steps** (the featurization notebook and the mass spectra visualizer). Same columns as the original dataset (with the SMILES column named `SMILES`), with the m/z values up to 600 and only molecules with a valid SMILES and a molecular weight of at most 600.
- `corrected_df.csv`: all molecules after missing SMILES were filled in, before any molecule was removed.
- `invalid_df.csv`: the removed molecules, so you can check them: missing or unreadable SMILES, mixtures (`.` in the SMILES), SMILES whose formula does not match the `Form` column, and molecules heavier than 600.
