from dotenv import load_dotenv
import os


from Code.util_methods import NNUtils
import pandas as pd
import deepchem as dc
import numpy as np
import selfies as sf
from tqdm.notebook import tqdm
import deepchem as dc
import json
from Code.db_search_methods import import_jcamp_spectra

print(f"Current working directory: {os.getcwd()}")

# project root, found from this file's location so it works from any working directory
base = NNUtils.find_project_root(os.path.dirname(os.path.abspath(__file__)))
#print(f"Project root found: {base}")

load_dotenv(f'{base}/.env')





def predict_selfies_from_spectra(model_name, jcamp_spectra_file_name=None, spectra_df=None, measurement_numbers=None, subset_size=100):
    """
    Predict the SELFIES from the spectra using the trained model.
    :param model_name: Name of the model to use for prediction (e.g. SLF2_no_norm_tuned_15) (str)
    :param jcamp_spectra_file_name: Name of the jcamp file containing the spectra that needs to be imported (use of spectra df has not been imported yet) (str) (default: None)
    :param spectra_df: Spectra to use for prediction (use of spectra df has already been imported). If both provided, spectra_df will be used. (Pandas dataframe) (default: None)
    :param measurement_numbers: List of the measurement numbers. The index of the number corresponds to the index of the measurement in the DataFrame, and the number corresponds to the number of the measurement in the JCAMP file. It is useful when some spectra from the jcamp gets removed and the measurement numbers are not continuous anymore. Only use when spectra_df is provided. (list) (default: None)
    :param subset_size: DO NOT MODIFY! Size in % of the subset to use for prediction. Only for randomly sampled subsets. In the provided version, no model was trained on randomly sampled subset. (Default: 100) (int)
    :return: DataFrame containing the predicted SELFIES and SMILES (columns: ID, Predicted_SMILES, Predicted_SELFIES) (Pandas DataFrame)
    """

    model_full_name = f"{model_name}_{subset_size}"

    if spectra_df is None and jcamp_spectra_file_name is None:
        raise RuntimeError("jcamp_spectra_file_name or spectra_df must be provided.")
    
    # load spectra
    if spectra_df is None:
        spectra_df, measurement_numbers = import_jcamp_spectra(jcamp_spectra_file_name)


    # load model
    model_parameters_path = f'{base}/Models/{model_name}/{model_full_name}_parameters.json'
    with open(model_parameters_path, 'r') as json_file:
        model_parameters = json.load(json_file)

    model_path = f'{base}/Models/{model_name}/{model_full_name}_model'

    model = dc.models.MultitaskClassifier(
        n_tasks=model_parameters['n_tasks'],
        n_features=model_parameters['n_features'],
        layer_sizes=model_parameters['layer_sizes'],
        dropouts=model_parameters['dropouts'],
        learning_rate=model_parameters['learning_rate'],
        batch_size = model_parameters['batch_size'],
        model_dir = model_path
    )
    model.restore()
    
    # load selfies group dict
    selfies_group_dict_path = f'{base}/Models/{model_name}/selfies_group_dict_{model_name}.json'
    with open(selfies_group_dict_path, 'r') as json_file:
        selfies_group_dict = json.load(json_file)


    # create a dictionairy (itos) to transfer the hot-encoding array into a array of SELFIES and SMILES (transposed of the selfies_group_dict)
    itos = {}
    c = 0
    for i in selfies_group_dict:
        itos[selfies_group_dict[i]] = i

    # make prediction
    X = spectra_df.values.astype(np.float32)
    y_dummy = np.zeros((X.shape[0], model_parameters['n_tasks']), dtype=np.float32)
    pred_dataset = dc.data.NumpyDataset(X, y_dummy)
    predictions = model.predict(pred_dataset)

    # interpret the predictions (transform to SELFIES and SMILES)
    columns = ['ID', 'Predicted_SMILES', 'Predicted_SELFIES']
    res_df = pd.DataFrame(columns=columns)

    cutoff = 0.5  # predicted >= 0.5 will turn bit=1

    epsilon = 10e-7

    for spectrum_id in tqdm(range(len(spectra_df)), desc='Predicting SELFIES', unit='input spectrum'):  # loop over all test molecules
        # create hot-encoding array of molecule id
        pred = []
        # thresholding the predictions
        for i in predictions[spectrum_id]:
            if i[1] >= cutoff:  # index 1 is for the porbability of the class being 1 (index 0 is the probability of the class being 0)
                pred.append(1)
            else:
                pred.append(0)

        predicted_selfies = ''
        a = len(pred)
        b = len(itos)
        c = int(a / (b + epsilon))

        # iterate through the indexes of the prediction (one prediction is the one hot encoding of a SELFIES part)
        for i in range(c):
            # iterate through the indexes of the itos dictionary (length of a one hot encoding)
            for q in range(b):
                if pred[i * b + q] == 1 and itos[q] != '[nop]':
                    # print (itos[q])
                    predicted_selfies = predicted_selfies + (itos[q])
                    # go to the encoding ot the next SELFIES part after the first 1 has been found for the one hot encoding
                    # break
        predicted_smiles = sf.decoder(predicted_selfies)

        res_df.loc[spectrum_id] = [spectrum_id, predicted_smiles, predicted_selfies]

    return res_df, measurement_numbers
