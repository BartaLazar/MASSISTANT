# MASSISTANT

![img.png](img.png)


## What is MASSISTANT?

MASSISTANT is a tool for predicting de novo SELFIES representation of a molecule from its EI mass spectrum. Developed by Lazar Barta at Envalior Materials as part of a master internship at Maastricht University. 

**Disclaimer**: The models were trained on the commercial NIST EI mass spectra dataset and is not provided. You can find an example of the required format in the `Dataset` folder.

## Approach
The models are trained on EI mass spectra and the encoded SELFIES representation of the corresponding molecule. No matter how SELFIES parts are put together, it will always result in a valid molecule. Using this property of SELFIES, the model predicts SELFIES parts from a mass spectrum. These SELFIES parts together will provide the predicted molecule.

## Train your own model
**For a detailed step-by-step guide, from cleaning the dataset to predicting with your trained model, see [TRAINING.md](TRAINING.md).** The short version:

The easiest way to get all the needed libraries is the Docker container described in "Docker image for training" below. Run the notebooks in this order, each from its own folder; each step uses the output of the previous one. The readme file in each folder describes its files in more detail.

1) Import your dataset in the `Dataset` folder, as a `.csv` or `.pkl` file. It must have the same columns as `Dataset/example_data.csv` (see `Dataset/readme.md`).
2) Use `Code/data_cleaning.ipynb` to clean your dataset. Before running it, set `PATH` at the top of the notebook to your dataset (relative to the `Code` folder, for example `"../Dataset/my_dataset.csv"`). It creates `Dataset/Mass_spectra/cleaned_df.csv`, which is necessary to train your models.
3) Encode the SELFIES representation of your dataset using `Code/Full_systems/Selfies_Mol/Featurization/selfies_featurization_one_hot.ipynb`. A one-hot encoding of the SELFIES representation is necessary to train the models. This notebook also creates the SELFIES dictionary (`selfies_group_dict.json`) and the train and test data for the model. Afterwards, set `ENCODING_BITS` in `.env` to the number of entries in `selfies_group_dict.json`.
4) To train your models, use `Code/Full_systems/Selfies_Mol/Multitask_Classifier/SELFIES_multitask_tuner.ipynb`. In its last cell, give your models a name (`model_name_`) and either:
   - set `rounds` to the number of models to train with random hyperparameters, or
   - describe the models to train in `manual_combinations` and pass `manual_combinations=manual_combinations` (with `rounds=0`).

   As provided (`rounds=0` and no combinations), the cell trains nothing. Each model is trained, evaluated on the test set and saved in `Code/Full_systems/Selfies_Mol/Multitask_Classifier/Models`.
5) Run `Code/Full_systems/Selfies_Mol/Multitask_Classifier/Utils/global_summary_creator.ipynb` to compare the trained models in `Models/global_summary.csv`.

## Predict SELFIES representation from mass spectra
Switch to the [`prediction-preview-1.0`](https://github.com/BartaLazar/MASSISTANT/tree/prediction-preview-1.0) branch to see how prediction works.

**Note:** no trained models are included. The model weights cannot be distributed, so the prediction notebook on that branch shows the saved results of an example run, but it cannot predict new spectra without your own trained models.

## Files in this folder
`.env` contains environment variables for the project. You can modify the variables to your needs, but it is not necessary. Only adjust them when you are familiar with the project structure and the functioning of the code.
`.rootfolder` is a marker file to indicate the root folder of the project. It is used by the scripts to navigate to the root folder of the project. **Do not delete this file.**

## Find out more
Read our publication MASSISTANT: A Deep Learning Model for De Novo Molecular Structure Prediction from EI‑MS Spectra via SELFIES Encoding at this [link](https://www.sciencedirect.com/science/article/pii/S002196732500562X#refdata001).

## Docker image for training
The `Dockerfile` and `docker-compose.yml` in this repository build an image with everything needed to clean the data, featurize the SELFIES and train the models (Python 3.11, PyTorch with CUDA 12 support, DeepChem, RDKit, SELFIES, JupyterLab).

1) Install [Docker](https://docs.docker.com/get-started/get-docker/) (on Windows and macOS: Docker Desktop) and start it.
2) Open a terminal in this repository folder and build and start the container:
   - with an NVIDIA GPU (needs the NVIDIA driver, plus the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) on Linux or Docker Desktop with WSL 2 on Windows):
     ```
     docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
     ```
   - without a GPU (training is much slower):
     ```
     docker compose up -d --build
     ```
   The first build downloads and installs everything and takes a while.
3) Open **http://127.0.0.1:8888/lab?token=MASSISTANT** in your browser and follow the steps in "Train your own model".
4) Stop the container with `docker compose stop` and start it again with `docker compose start`.

The repository folder is shared with the container: your dataset, the featurized data and the trained models are saved in this folder on your computer and are kept when the container stops or is removed.

## Quote
J. Mommers, L. Barta, M. Pietrasik, and A. Wilbik, “MASSISTANT: A Deep Learning Model for De Novo Molecular Structure Prediction from EI‑MS Spectra via SELFIES Encoding,” Journal of Chromatography A, p. 466216, Jul. 2025, doi: 10.1016/j.chroma.2025.466216.

## Contact
[Lazar Barta](mailto:ld.barta@student.maastrichtuniversity.nl), 
[John Mommers](mailto:john.mommers@Envalior.com)
