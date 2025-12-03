# 🧠 MTSSRL-MD: Multi-Task Self-Supervised Representation Learning for EEG Signals Across Multiple Datasets
Overview

MTSSRL-MD is a unified framework for EEG representation learning that integrates multi-dataset pretraining and multi-task self-supervised representation learning (SSRL) to address label scarcity and overfitting in sleep stage classification.
The framework leverages a Channel Alignment Module (CAM) with Fourier-based spatial attention to harmonize heterogeneous channel montages across datasets, and jointly optimizes three complementary self-supervised objectives.

## Key Features

- **Multi-Dataset Pretraining:** Jointly learns generalizable EEG representations across SleepEDF-20, ISRUC-S1, and ANPHY-Sleep.
- **Multi-Task SSL Objectives:** Combines three pretext tasks — Augmentation Contrastive (SimSiam), Temporal Shuffling, and Frequency Band Masking — optimized via Uncertainty Weighted Loss.
- **Channel Alignment Module (CAM):** Aligns EEG channels across datasets using spatial attention and Fourier embeddings.
- **Efficient Fine-Tuning:** A single pretrained encoder can adapt to multiple downstream datasets with minimal labeled data.

## Environment Setup

```bash
conda env create -f environment.yml
```

Ensure EEG HDF5 datasets are organized under:
```bash
<Data_folder>/
    sleepedf_100Hz_new/
    isruc_s1_new/
    anphy_new/
```

## Run the Experiment

### 1. Pretraining Stage
Pretraining (Multi-Dataset, Multi-Task SSRL):

```bash
python main_mtssrlmd.py --task 'MULTI' --loss_mode 'uncertainty' \
    --hdf5_data_path "<Data_folder>" \
    --pretrain_dataset sleepedf_100Hz_new isruc_s1_new anphy_new \
    --pretrain_epochs 400 --batchsize 64 --learning_rate 1e-4
```

### 2. Fine-Tuning Stage
Fine-tune the pretrained encoder on a target dataset (e.g., SleepEDF):

```bash
python overall_test.py \
  --baseline 'MTSSRL-MD' \
  --stability_test True \
  --pretrain_dataset sleepedf_100Hz_new isruc_s1_new anphy_new \
  --finetune_dataset sleepedf_100Hz_new \
  --finetune_epochs 400 \
  --target_batchsize 64 \
  --ft_learning_rate 0.001 \
  --weight_decay 0.0001 \
  ---finetune_percentage 10
```

> **Note:** Other parameters are predefined in `args`.  
> Modify the output path if needed:
> ```python
> parser.add_argument('--output_path', type=str, default='<Output_Folder>')
> ```

## Framework Overview

| Component | Description |
|------------|-------------|
| **Channel Alignment Module (CAM)** | Fourier-based spatial attention aligning heterogeneous EEG montages. |
| **Shared Encoder** | Temporal–spectral feature extractor shared across datasets. |
| **Multi-Task SSL** | Combines Augmentation Contrastive, Temporal Shuffling, and Frequency Band Masking tasks. |
| **Uncertainty Weighted Loss** | Automatically balances SSRL objectives during pretraining. |
| **Fine-Tuning Classifier** | Attention pooling MLP + progressive layer unfreezing. |

## Datasets

| Dataset | Subjects | Channels | Sampling Rate | Label Set |
|----------|-----------|-----------|----------------|------------|
| **SleepEDF-20** | 20 | 2 | 100 Hz | {W, N1, N2, N3, REM} |
| **ISRUC-S1** | 100 | 6 | 200 Hz | {W, N1, N2, N3, REM} |
| **ANPHY-Sleep** | 29 | 11 | 1000 Hz | {W, N1, N2, N3, REM} |

**Preprocessing:**
- Resample to 100 Hz  
- 0.3–40 Hz 5th-order Butterworth filter  
- 30 s segmentation  


## Experimental Results Summary

MTSSRL-MD achieves robust performance across:
* Multiple datasets (SleepEDF-20, ISRUC-S1, ANPHY-Sleep)
* Various label regimes (10%, 50%, 100%)

The method consistently outperforms single-dataset and single-task SSRL baselines (RP, TS, CPC, SeqCLR) in Balanced Accuracy and Macro-F1.