# Code/Utils folder

General helper functions and small tools used across the project. Some functions are no longer used by the current notebooks but are kept for reference.

## Files
- `util_methods.py`: the `NNUtils` class, imported by all notebooks and scripts. Main functions:
  - data handling: `read_big_csv` (reads large CSV files in chunks), `divide_big_train_and_test_data` (train/test split for large datasets), `inner_join_big_dataframes`, `dataset_loader`;
  - molecules and SELFIES: `add_selfies_to_df` (converts SMILES to SELFIES), `selfies_similarity` (share of matching SELFIES parts between two SELFIES), `draw_molecule`, Morgan fingerprint helpers (`get_morgan_bits`, `get_morgan_bits_from_smiles`, `draw_morgan_bits`, `group_by_embedding`);
  - plotting: `visualize_spectra` (bar plot of one or more mass spectra);
  - project: `find_project_root` (finds the root folder through the `.rootfolder` marker file), `beautify_json`.
- `mass_spectra_visualizer.ipynb`: shows molecules from the cleaned dataset (`Dataset/Mass_spectra/cleaned_df.csv`) with their structure, their mass spectrum and their Morgan fingerprint bits. Select the molecules to show at the top of the notebook.
- `PKL_reader.ipynb`: opens any `.pkl` file (for example the train and test sets created by the featurization step) as a table, to inspect its content. Set `FILEPATH` (and optionally `FILTER_COLUMNS`) at the top of the notebook.
