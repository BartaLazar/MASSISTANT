# Training environment for MASSISTANT (data cleaning, SELFIES featurization, model training).
# GPU-ready (NVIDIA CUDA 12); also runs on CPU, but training is much slower there.
#
# Build and start with Docker Compose (see README):
#   docker compose up -d --build                                                  (CPU)
#   docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build  (NVIDIA GPU)
FROM nvidia/cuda:12.6.3-cudnn-devel-ubuntu22.04

RUN apt-get update
RUN DEBIAN_FRONTEND=noninteractive apt-get install -y wget bzip2
RUN DEBIAN_FRONTEND=noninteractive apt-get install -y cuda-toolkit-12-6
RUN DEBIAN_FRONTEND=noninteractive apt-get upgrade -y
RUN rm -rf /var/lib/apt/lists/*

RUN apt-get update && apt-get install -y sudo \
    wget \
    curl \
    unzip \
    gcc \
    g++ \
 && rm -rf /var/lib/apt/lists/*

RUN wget https://repo.anaconda.com/miniconda/Miniconda3-py311_24.7.1-0-Linux-x86_64.sh  && \
    bash Miniconda3-py311_24.7.1-0-Linux-x86_64.sh -b -p /opt/conda && \
    rm Miniconda3-py311_24.7.1-0-Linux-x86_64.sh

# add conda to path
ENV PATH=/opt/conda/bin:$PATH

ENV PYTHONPATH=/MASSISTANT

# set the working directory
WORKDIR /MASSISTANT

RUN conda create -n MASSISTANT python=3.11 --yes

# Activate the Conda environment during build steps
SHELL ["conda", "run", "-n", "MASSISTANT", "/bin/bash", "-c"]

RUN conda config --add channels defaults
RUN conda config --add channels conda-forge
RUN conda config --add channels pytorch

# Install dependencies (numpy and scipy pinned so later installs cannot upgrade them)
RUN conda install -n MASSISTANT -y numpy=1.26.4 scipy=1.15.1
RUN conda install -n MASSISTANT -y notebook=7.2.2
RUN conda install -n MASSISTANT -y jupyter notebook
RUN conda install -n MASSISTANT -y ipywidgets=8.1.5
RUN conda install -n MASSISTANT -y pandas=2.2.2
RUN conda install -n MASSISTANT -y scikit-learn=1.5.1
RUN conda install -n MASSISTANT -y tqdm=4.66.5
RUN conda install -n MASSISTANT -y pillow=10.4.0
RUN conda install -n MASSISTANT -y matplotlib=3.9.2
RUN conda install -n MASSISTANT -y keras-tuner=1.4.7
RUN conda install -n MASSISTANT -y rdkit=2024.09.3
RUN conda install -n MASSISTANT -y selfies=2.1.1
RUN conda install -n MASSISTANT -y cirpy=1.0.2
RUN conda install -n MASSISTANT -y gcc=12.4.0
RUN conda install -n MASSISTANT -y sqlite=3.47.0
RUN conda install -n MASSISTANT -y tensorflow=2.17.0
RUN conda install -n MASSISTANT -y keras=3.4.1
RUN conda install -n MASSISTANT -y optuna=4.0.0
RUN conda install -n MASSISTANT -y python-dotenv=0.21.0
RUN conda install -n MASSISTANT -y numba=0.60.0
RUN conda install -n MASSISTANT -y pytest=7.4.4
RUN conda install -n MASSISTANT -y pydot=1.4.2
RUN conda install -n MASSISTANT -y streamlit=1.38.0

RUN pip install --upgrade pip

# PyTorch 2.5.1 with CUDA 12.4 support. Installed with pip because conda only picks a
# CUDA build when it sees a GPU, which is never the case while building an image.
# The wheel also works on machines without a GPU.
RUN pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124

RUN pip install deepchem==2.8.0

# Ensure the symbolic link exists
RUN ln -sf /opt/conda/envs/MASSISTANT/lib/libstdc++.so.6.0.33 /opt/conda/envs/MASSISTANT/lib/libstdc++.so.6

ENV LD_LIBRARY_PATH=/opt/conda/envs/MASSISTANT/lib/libstdc++.so.6:$LD_LIBRARY_PATH

# Project files last, so changing code does not reinstall all packages
COPY . .

# JupyterLab login token (link: http://127.0.0.1:8888/lab?token=MASSISTANT)
ENV JUPYTER_TOKEN=MASSISTANT

# Expose Jupyter's default port
EXPOSE 8888

# Start JupyterLab inside the MASSISTANT conda environment
CMD ["conda", "run", "--no-capture-output", "-n", "MASSISTANT", "jupyter", "lab", "--allow-root", "--no-browser", "--ip=0.0.0.0", "--port=8888"]
