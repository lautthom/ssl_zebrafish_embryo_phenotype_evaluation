# Self-supervised learning for zebrafish embryo phenotype evaluation: Systematic comparison of algorithms, label-efficient classification, and transfer learning

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Code accompanying:

> Lautenschlager, T., Hayot, G., Brassart, Q., Yamachui Sitcheu, A. J., Schilpp, L., Geroski, T., Goldanova, T., Allgeier, S., Soubri&eacute;, T., Nikolic, M., Dickmeis, T., Mikut, R. & Friederich, N. (2026). *Self-supervised learning for zebrafish embryo phenotype evaluation: Systematic comparison of algorithms, label-efficient classification, and transfer learning* Journal, Vol(Issue), pages. https://doi.org/10.xxxx/xxxxx

## Overview
This repository contains code for dataset construction from the [EmbryoNet dataset](https://kondata.uni-konstanz.de/radar/en/dataset/vduFUywzdHVchMaC) as used in the paper, for running supervised architecture comparison (Step 1 of the study plan), running the self-supervised algorithm comparison (Step 2), running the evaluation of different pretraining strategies and label-efficient classification (Step 3), running the Augmentation study (Step 4), and testing the transfer to a new setting (Step 5), as well as creating the figures in the paper.

## Repository structure
```
├── benchmark/                  Files for step 1-4 of the study plan (requires MMPretrain installation)
│  └── embryonet_testing/       MMPretrain config files
│  │  ├── augmentations/        Config files for augmentation testing (step 4 of the study plan)
│  │  ├── pretraining/          Config files for pretraining strategy and label-efficient classification testing (step 3 of the study plan)
│  │  ├── self_supervised/      Config files for self-supervised algorithm benchmarking; also includes lightly training files (step 2 of the study plan)
│  │  └── supervised/           Config files for supervised network comparison (step 1 of the study plan)
│  ├── third_party/             Files for kNN evaluations adapted from DINO repo
│  ├── utils/                   Helper scripts for backbone extraction and conversion between different frameworks
│  └── *.sh                     Slurm scripts for evaluation runs on HPC cluster
├── figures/                    Code for paper figures
├── preprocessing/              Files used for dataset creation 
├── transfer/                   Files for transfer study (step 5 of the study plan)
├── LICENSE                     License file
├── README.md                   README file
└── requirements.txt            Requirements file
```

## Installation

```bash
git clone https://github.com/lautthom/ssl_zebrafish_embryo_phenotype_evaluation.git
cd ssl_zebrafish_embryo_phenotype_evaluation

conda create -n ssl_embryo python=3.11
conda activate ssl_embryo
pip install -r requirements.txt
```

### MMPretrain installation

The code for Step 1-4 requires a [MMPretrain](https://github.com/open-mmlab/mmpretrain) installation:

```bash
cd benchmark
git clone https://github.com/open-mmlab/mmpretrain.git
cd mmpretrain
pip install -e .
```

The given config files should be copied from the ```benchmark/embryonet_testing``` directory into the ```mmpretrain/configs``` directory.

Note that MMPretrain might need to be modified to be able to load models when using newer torch versions. For reproducible runs an Albumentations seed must be set as well within MMPretrain (for the study ```seed=0``` was used).

## Data
EmbryoNet data and the original EmbryoNet model can be downloaded [here](https://kondata.uni-konstanz.de/radar/en/dataset/vduFUywzdHVchMaC).  
Transfer dataset can be downloaded [here](https://zenodo.org/records/23804556).  
Selected models from the study are published [here](https://zenodo.org/records/24869743).  

### Dataset construction
From the published EmbryoNet dataset, ```preprocessing/make_crops.py``` is used to extract the crops from the whole well images. This has to be done on every single subdirectory of the EmbryoNet dataset. During the extraction, the whole well images are deleted to conserve disk space.
Preprocessing with ```preprocessing/make_train_dataset.py``` and ```preprocessing/make_test_dataset.py``` gives the dataset needed for step 1-4 of the study plan.
```preprocessing/make_train_dataset.py``` constructs training and validation dataset used in the paper from the predefined training dataset of EmbryoNet. A 90/10 split is applied and only images from 25 hours post fertilization (hpf) to 26 hpf are used in the construction of the datasets. Begin and end of time-frame from which crops should be used can be adjusted through the CLI via ```--min_hour``` and ```--max_hour```. For the label-efficient testing in Step 3, fractions of the training and validation dataset can be extracted. ```--finetuning_data_split``` can be used to specify the fraction that should be extracted. 
```preprocessing/make_test_dataset.py``` extracts the test dataset used in the paper. The test dataset uses crops from a single time point, 26 hpf. The value can be adjusted through the CLI via ```--test_time```.
The extracted dataset should be saved as ```data``` in the ```benchmark``` directory. It should include ```1split_25h_26h``` with ```train``` and ```val``` subdirectories and ```26_test```. For label-efficient classification testing ```0.5split_25h_26h```,  ```0.2split_25h_26h```, ```0.1split_25h_26h```, and ```0.05split_25h_26h``` each with the ```train``` and ```val``` subdirectories that are automatically generated by ```preprocessing/make_train_dataset.py```. 
### Step 1: Supervised architecture comparison
Comparison of different supervised network architectures, including ResNets, ConvNeXt-v1s, ConvNeXt-v2s, vanilla vision transformers and Swin-v2 transformers. The used MMPretrain config files are located in ```benchmark/embryonet_testing/supervised```. The ```benchmark/supervised+label_efficiency.sh``` file was used to run the evaluations on an HPC cluster managed via Slurm. ```baseline_embryonet.py``` was used to get the EmbryoNet baseline.
### Step 2: Self-supervised algorithm comparison
Comparison of different self-supervised algorithms for convolutional neural networks, including SimCLR, MoCov2, BYOL, Barlow Twins, SwAV, and DINO with ResNet50 and ConvNeXt-v2 pico as backbones. The used MMPretrain config files are located in ```benchmark/embryonet_testing/self_supervised```. All algorithms are evaluated using linear probing, non-linear probing via an MLP head, and kNN. The ```benchmark/ssl_resnet+label_efficiency.sh```, ```benchmark/ssl_convnext.sh```, and ```benchmark/dino.sh``` files were used to run the evaluations on an HPC cluster managed via Slurm. 
### Step 3: Pretraining strategies and label-efficient classification
Comparison of different pretraining strategies using SwAV and a ResNet50 backbone. SwAV is pretrained on IN1k, EmbryoNet or both and compared to a supervised baseline trained on IN1k. All configurations are evaluated using linear probing, non-linear probing via an MLP head, and kNN. The ```benchmark/ssl_resnet+label_efficiency.sh```, ```benchmark/ssl_in1k_training.sh```, and ```benchmark/supervised+label_efficiency.sh``` files were used to run the evaluations on an HPC cluster managed via Slurm. SwAV pretraining on both datasets is achieved by first running ```benchmark/ssl_in1k_training.sh``` for IN1K pretraining and after that ```benchmark/ssl_resnet+label_efficiency.sh``` for EmbryoNet pretraining. ```benchmark/knn_sweep.sh``` is used to run a kNN evaluation using the validation dataset to determine the best backbone from the EmbryoNet pretraining for evaluation (as described in the paper).
Further, the pre-trained backbones are finetuned and evaluated on differing fractions of the training dataset to evaluate label-efficient classification. An additional baseline is trained from scratch on the respective fraction of the training dataset. The ```benchmark/ssl_resnet+label_efficiency.sh```, ```benchmark/supervised+label_efficiency.sh```, and ```benchmark/supervised_3rdparty_label_efficiency.sh``` files were used to run the evaluations on an HPC cluster managed via Slurm. 
### Step 4: Augmentation study
Comparison of different numbers of augmentations from the augmentation pipeline. The ```benchmark/ssl_resnet+label_efficiency.sh``` file was used to run the evaluations on an HPC cluster managed via Slurm.
### Step 5: Transfer to a new setting
Comparison of zero-shot transfer and XGB classification on top of frozen encoder features for both the published EmbryoNet model, and the best model from the rest of the steps (SwAV trained for 800 epochs from Step 3). ```transfer/transfer_embryonet.py``` runs the EmbryoNet evaluations and ```transfer/transfer_swav.py``` the SwAV evaluations. Data and the ```falsely_cropped_imgs.txt``` file are published in the Transfer Dataset. Transfer dataset and ```falsely_cropped_imgs.txt``` should be copied into the ```transfer``` directory. The SwAV model is published with the other selected models, the Embryonet model is published alongside the original EmbryoNet model. Both models should be copied top-level directory of the repo.

## Citation
```bibtex
@article{lautenschlager2026self,
  title   = {Self-supervised learning for zebrafish embryo phenotype evaluation: Systematic comparison of algorithms, label-efficient classification, and transfer learning},
  author  = {Lautenschlager, T. and Hayot, G. and Brassart, Q. and Yamachui Sitcheu, A. J. and Schilpp, L. and Geroski, T. and Goldanova, T. and Allgeier, S. and Soubri\'{e}, T. and Nikolic, M. and Dickmeis, T. and Mikut, R. and Friederich, N.},
  journal = {Journal},
  year    = {2026},
  doi     = {10.xxxx/xxxxx}
}
```

## Credits
DINO is implemented using [LightlySSL](https://github.com/lightly-ai/lightly). Code for kNN evaluations is adapted from the [DINO](https://github.com/facebookresearch/dino) repository.

## License
This project is licensed under the [MIT License](LICENSE) except for files in ```benchmark/third_party/```, which are licensed under the [Apache License 2.0](benchmark/third_party/LICENSE).

## Acknowledgments
This work has received funding from the European Union's HORIZON-CL4-2023-RESILIENCE-01 Research and Innovation
programme under Grant Agreement No 101138387 (TOXBOX). Views and opinions expressed are however those of the authors
only and do not necessarily reflect those of the European Union. The European Union cannot be held responsible for them.

## Contact
Thomas Lautenschlager – thomas.lautenschlager@kit.edu.