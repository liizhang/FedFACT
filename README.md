# FedFACT

This repository is built based on PyTorch, containing the code for FedFACT (A Provable Framework for Controllable Group-Fairness Calibration in Federated Learning).

## Abstract

With the emerging application of Federated Learning (FL) in decision-making scenarios, it is imperative to regulate model fairness to prevent disparities across sensitive groups (e.g., female, male). Current research predominantly focuses on two concepts of group fairness within FL: Global Fairness (overall model disparity across all clients) and Local Fairness (the disparity within each client). However, the non-decomposable, non-differentiable nature of fairness criteria poses two fundamental, unresolved challenges for fair FL: (i) Harmonizing global and local fairness, especially in multi-class setting; (ii) Enabling a controllable, optimal accuracy-fairness trade-off. To tackle these challenges, we propose a novel controllable federated group-fairness calibration framework, named FedFACT. FedFACT identifies the Bayes-optimal classifiers under both global and local fairness constraints, yielding models with minimal performance decline while guaranteeing fairness. Building on the characterization of the optimal fair classifiers, we reformulate fair federated learning as a personalized cost-sensitive learning problem for in-processing and a bi-level optimization for post-processing. Theoretically, we provide convergence and generalization guarantees for FedFACT to approach the near-optimal accuracy under given fairness levels. Extensive experiments on multiple datasets across various data heterogeneity demonstrate that FedFACT consistently outperforms baselines in balancing accuracy and global-local fairness.

## Framework

### In-processing

<p align="center">
  <img src="fedlearn/utils/in_processing.jpg" alt="In-processing framework" width="800"/>
</p>

### Post-processing

<p align="center">
  <img src="fedlearn/utils/post_processing.jpg" alt="Post-processing framework" width="800"/>
</p>

## Installation

The code is tested on Python 3.12. The dependencies can be installed using the following command. (Before proceeding, it is recommended to create a new conda environment.)

```bash
pip install -r requirements.txt
```

## Dataset

- Adult
  
  - Download the following files:
  
  - https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.data
    
    https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.test
    
    https://archive.ics.uci.edu/ml/machine-learning-databases/adult/adult.names
  
  - Place it in the folder: data/adult/raw_data

- ENEM
  
  - Download from https://download.inep.gov.br/microdados/microdados_enem_2020.zip
  
  - unzip microdados_enem_2020.zip, place them in the folder: data/enem/raw_data

- CelebA
  
  - Download files from https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html
    
    - img_align_celeba.7z
    
    - identity_CelebA.txt
    
    - list_attr_celeba.txt
  
  - unzip img_align_celeba.7z, place them in the folder: data/celeba/raw_data

- Compas
  
  - Download
  
  - https://raw.githubusercontent.com/propublica/compas-analysis/master/compas-scores-two-years.csv
  
  - Place it in the folder: data/compas/raw_data

## Running the Code

**Run main.py to train the model.**

Example: Run fedavg and FedFACT with Adult.

```
python main.py --algorithm fedavg --data adult --num_round 50 --local_lr 0.001

python main.py --algorithm fedfactin --data adult --num_users 5 --fairness_constraints DP --global_constraints 0.01
```

**Important Arguments:**

This codebase supports both **in-processing** and **post-processing** methods for controllable fairness calibration in federated learning.  

- `fairness_constraints`: specifies the fairness criterion to be enforced, such as `DP` or `EO`  
- `fairness_type`: determines whether the task is in the **binary-classification** or **multi-classification** setting  
- `global_constraints`: controls the target fairness level at the **global** level  
- `local_constraints`: controls the target fairness level at the **local** level  

For additional details on the configurable parameters, please refer to the annotations in `options.py`.

On heterogeneous splits, DP compares observed sensitive groups. Binary EO
compares groups separately for each true label and takes the maximum of the
available gaps. Multiclass DP and EOP keep the group-to-population comparison
for groups and labels with support. A local metric without a comparison is
reported as `nan` and excluded from local aggregates. Global metrics pool
counts first, including samples from clients with undefined local metrics.

## Citation

``` 
@inproceedings{zhang2025fedfact, 
title={Fed{FACT}: A Provable Framework for Controllable Group-Fairness Calibration in Federated Learning}, 
author={Li Zhang and Zhongxuan Han and XiaoHua Feng and Jiaming Zhang and Yuyuan Li and Chaochao Chen}, 
booktitle={The Thirty-ninth Annual Conference on Neural Information Processing Systems}, 
year={2025}, 
url={https://openreview.net/forum?id=6lCY5bLW8E} 
}
```
