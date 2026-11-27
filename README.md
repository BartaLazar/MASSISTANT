# MASSISTANT

![img.png](img.png)


## What is MASSISTANT?

MASSISTANT is a tool for predicting de novo SELFIES representation of a molecule from its EI mass spectrum. Developed by Lazar Barta at Envalior Materials as part of a master internship at Maastricht University. 

**Disclaimer**: The models were trained on the commercial NIST EI mass spectra dataset, which is not provided.

## Approach
The models are trained on EI mass spectra and the encoded SELFIES representation of the corresponding molecule. No matter how SELFIES parts are put together, it will always result in a valid molecule. Using this property of SELFIES, the model predicts SELFIES parts from a mass spectrum. These SELFIES parts together will provide the predicted molecule.

## Predict SELFIES representation from mass spectra
1) Put your JCAMP-DX (`.jdx`) spectra file in the `Jcamp_spectra` folder.
2) Open `predict_from_selfies.ipynb`.
3) Set `SPECTRA_FILE` to the name of your spectra file and `MODEL_NAME` to the name of one of the folders in `Models` (default: `SLF2_no_norm_tuned_15`).
4) Run all cells. For each spectrum, the notebook shows the predicted SELFIES and SMILES, a drawing of the molecule and additional information from PubChem.

## Project layout
```
MASSISTANT/
├── predict_from_selfies.ipynb   prediction notebook
├── Code/                        helper modules used by the notebook
│   ├── db_search_methods.py         import of JCAMP-DX spectra
│   ├── SELFIES_DC_multitask.py      loading a model and predicting SELFIES
│   └── util_methods.py              plotting, molecule drawing, PubChem lookup
├── Models/                      trained models, one folder per model
│   └── <model>/
│       ├── <model>_100_parameters.json       model settings
│       ├── selfies_group_dict_<model>.json   SELFIES vocabulary of the model
│       ├── <model>_100_evaluation.json, _summary.txt, _predictions.csv   test results (*)
│       └── <model>_100_model/                model weights (checkpoint1-5.pt) (*)
├── Jcamp_spectra/               input spectra (example: spectra.JDX)
├── .env
└── .rootfolder
```

The models were trained with this version's training code, which is not included here: this version is for prediction only.

(*) Not included in the public Docker image: the model weights (`.pt` files) and the `_predictions.csv` files.

## Files in this folder
- `.env` contains environment variables for the project. You can modify the variables to your needs, but it is not necessary. Only adjust them when you are familiar with the project structure and the functioning of the code. `MAX_MASS` must match the models (600).
- `.rootfolder` is a marker file to indicate the root folder of the project. It is used by the scripts to navigate to the root folder of the project. **Do not delete this file.**

## Find out more
Read our publication MASSISTANT: A deep learning model for De Novo molecular structure prediction from EI‑MS spectra via SELFIES encoding in the Journal of Chromatography A at this [link](https://doi.org/10.1016/j.chroma.2025.466216).

## Docker image
The public preview image contains the code, the prediction notebook (with the outputs of an example run), the example spectra and the model settings, together with all the libraries needed to run them.

**The trained model weights are not included**, because they cannot be distributed. Without them, the notebook shows the saved example results, but it cannot predict new spectra.

### Install
1) Install [Docker](https://docs.docker.com/get-started/get-docker/) (on Windows and macOS: Docker Desktop) and start it.
2) Download the image (it takes about 1.7 GB of disk space):
   ```
   docker pull bartalazar/massistant:preview.1.0
   ```
   The image is built for `linux/amd64`. On Apple Silicon Macs, Docker runs it through emulation, which is slower.

### Run for the first time
1) Create and start the container (copy the whole line):
   ```
   docker run -d --name massistant -p 127.0.0.1:8888:8888 -v massistant_data:/MASSISTANT bartalazar/massistant:preview.1.0
   ```
   - `--name massistant` names the container, so you can stop and start it later.
   - `-v massistant_data:/MASSISTANT` keeps all project files (notebook, results, files you add) in a Docker volume called `massistant_data`. Your changes are kept when the container stops, and even if the container is removed.
2) Open this link in your browser:

   **http://127.0.0.1:8888/lab?token=MASSISTANT**

   If JupyterLab asks for a password or token, enter `MASSISTANT`.
3) Open `predict_from_selfies.ipynb`.

Keep `127.0.0.1:` in the `docker run` command: it makes JupyterLab reachable only from your own computer. To use your own password instead of `MASSISTANT`, add `-e JUPYTER_TOKEN=your-password` to the `docker run` command and use it in the link.

### Stop and start again
1) Save your notebook in JupyterLab (`Ctrl+S`, or `Cmd+S` on macOS).
2) Stop the container:
   ```
   docker stop massistant
   ```
   The container is only stopped, not deleted, and your files stay as they are.
3) Start it again later:
   ```
   docker start massistant
   ```
   Then open **http://127.0.0.1:8888/lab?token=MASSISTANT** again.

Only `docker rm massistant` deletes the container. Even then, your files stay in the `massistant_data` volume and come back when you run the command from step 1 again. They are only deleted with `docker volume rm massistant_data`.

### Use your own spectra or model weights
Everything runs inside Docker: your files are copied into the container and stored in the `massistant_data` volume, not on your computer.

- **Spectra:** in JupyterLab, open the `Jcamp_spectra` folder in the file browser and drag your `.jdx` file into it (or use the **Upload** button). Then set `SPECTRA_FILE` in the notebook to its name.
- **Model weights** (if you have them): copy each model's `checkpoint*.pt` files into its `_model` folder with `docker cp`, for example:
  ```
  docker cp checkpoint1.pt massistant:/MASSISTANT/Models/SLF2_no_norm_tuned_15/SLF2_no_norm_tuned_15_100_model/
  ```

To get a file out of the container, right-click it in the JupyterLab file browser and choose **Download**.

## Quote
John Mommers, Lazar Barta, Marcin Pietrasik, Anna Wilbik,
MASSISTANT: A deep learning model for De Novo molecular structure prediction from EI‑MS spectra via SELFIES encoding,
Journal of Chromatography A,
Volume 1759,
2025,
466216,
ISSN 0021-9673,
https://doi.org/10.1016/j.chroma.2025.466216.

## Contact
[Lazar Barta](mailto:ld.barta@alumni.maastrichtuniversity.nl), 
[John Mommers](mailto:john.mommers@Envalior.com)
