# Dataset folder

Put your mass spectra dataset here. The data cleaning notebook (`Code/data_cleaning.ipynb`) reads it from here and writes its results to `Mass_spectra/`.

The models were trained on the commercial NIST EI mass spectra dataset, which cannot be distributed and is therefore not included.

## Dataset format
`example_data.csv` shows the expected format with one molecule. The dataset can be a `.csv` or a `.pkl` (pandas DataFrame) file with one row per molecule and these columns:

| Column | Content |
|---|---|
| `Name` | name of the molecule |
| `Form` | molecular formula, for example `C6H14S` |
| `Mw` | molecular weight |
| `Cas` | CAS registry number |
| `mz1` ... `mz1000` | intensity of the spectrum at each m/z value, scaled so that the highest peak is 999 (0 where there is no peak). Only `mz1` to `mz600` are used. |
| `smiles` | SMILES of the molecule. If it is missing, the cleaning notebook can look it up from the name or CAS number (`INFER_SMILES`). |
| `Filter_Form`, `Filter` | filter flags of the source data. They are not needed for training. |

## Files and folders
- `example_data.csv`: an example of the dataset format (one molecule).
- `Mass_spectra/`: the cleaned data created by the cleaning notebook (see its readme).
- `smiles_name_cas.csv` (created only with `INFER_SMILES`): the SMILES found online for each name and CAS number.
