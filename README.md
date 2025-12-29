# DAGML Implementation

## 1. Environment Setup

```bash
conda env create -f environment.yml
conda activate dagml-env

```

## 2. Dependencies and Model Weights


```bash
export ROOTDIR=/PATH-TO/DAGML/
cd $ROOTDIR

# ESM-GearNet repo
git clone https://github.com/DeepGraphLearning/ESM-GearNet.git
cd ESM-GearNet
```
Download ESM-GearNet weights (mc_esm_gearnet.pth) following their github instruction.

```bash
# Download ESM2 weights
wget https://dl.fbaipublicfiles.com/fair-esm/models/esm2_t33_650M_UR50D.pt

# TorchDrug repo
git clone https://github.com/DeepGraphLearning/torchdrug.git
```

Ensure your local directory structure conforms strictly to the following hierarchy before proceeding:

```text
DAGML/
├── ESM-GearNet/
│   ├── esm2_t33_650M_UR50D.pt
│   ├── mc_esm_gearnet.pth
│   └── torchdrug/
└── ...

```

## 3. Data Preparation

Acquire the requisite datasets and extract them into the `data` directory.

1. **PDBBind v2020.R1:** Download `index`, `refined-set`, and `v2020-other-PL` from [PDBBind Website](https://www.pdbbind-plus.org.cn/download).
2. **Curated Dataset:** Download from the [Project Google Drive](https://drive.google.com/drive/folders/1lYZxATh1d1_H4jqlF1AbBWEhj9ikKuA1?usp=sharing).


Organize the extracted files as follows:

```text
data/
├── pdbbind2020/
│   ├── index/
│   ├── refined-set/
│   └── v2020-other-PL/
└── curated_dataset/
    ├── curated_dataset_final.csv
    ├── embeddings/
    └── temp_pdb/

```

## 4. Usage

### Inference

To reproduce the performance metrics reported in the associated paper, use the pre-trained weights located in `outputs/*/best.pth`. Run the inference script pointing to the specific configuration file required.

```bash
# DAGML InterDomain
python inference.py --config config/dagml_id.yaml

# DAGML DomainEmbedding
python inference.py --config config/dagml_de.yaml

# Basic
python inference.py --config config/basic.yaml

```

### Training
Example of training full DAGML:
```bash
python main.py --config config/dagml_id.yaml

```



