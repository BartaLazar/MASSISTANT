# Code/Full_systems/Selfies_Mol/Multitask_Classifier/Models folder

The trained models and their results. Models trained with `SELFIES_multitask_tuner.ipynb` are saved here.

The models in this folder were trained on the commercial NIST EI mass spectra dataset with 100 % of the data. Because of the dataset's license, **the trained model weights and the test set predictions are not included in the repository.** Their settings and evaluation results are included, so the models can be reproduced with the same dataset.

## Content of a model folder
Each model has its own folder, `<model name>/`, containing `<model name>_<dataset size>/` (`100` = 100 % of the dataset; the current code always uses 100 %), which contains:

| File or folder | Content | In the repository |
|---|---|---|
| `<model name>_100_model/` | the trained model weights (`checkpoint1.pt` to `checkpoint5.pt`) | no |
| `<model name>_100_parameters.json` | the hyperparameters: number of inputs and outputs, layer sizes, dropout, learning rate, batch size, epochs | yes |
| `selfies_group_dict_<model name>.json` | the SELFIES dictionary the model was trained with (needed to decode its predictions) | yes |
| `<model name>_100_evaluation.json` | the evaluation results on the test set (share of correct predictions, fingerprint and SELFIES similarity) | yes |
| `<model name>_100_summary.txt` | a readable summary of the training and evaluation | yes |
| `<model name>_100_predictions.csv` | every prediction on the test set, next to the real molecule | no |
| `.done` | marker written when training and evaluation finished successfully. Without it, the model is not included in the global summary and is trained again (overwritten) by the tuner. | no |

## Files
- `global_summary.csv`: one line per finished model with its hyperparameters and results (share of exactly correct predictions and of predictions with a Tanimoto similarity of at least 0.6, 0.9 and 1). Created by `Utils/global_summary_creator.ipynb`; run that notebook again after training to update it.
- `tuning.csv` (created when you train): one line per model trained by the tuner, with its hyperparameters, its share of correct predictions and its training time.
