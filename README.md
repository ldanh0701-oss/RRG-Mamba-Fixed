# RRG-Mamba

**This is the data and code for the paper** `RRG-Mamba: Efficient Radiology Report Generation with State Space Model` (Original repository: [Eleanorhxd/RRG-Mamba](https://github.com/Eleanorhxd/RRG-Mamba)).

For reproduction of radiology report generation results in the paper, see the updated instructions and troubleshooting notes below.

## Overview

We have modularized and encapsulated the code into a readable structure. In brief, **RRG-Mamba** consists of three core components:
1. **Visual Extractor** (e.g., DenseNet-121 / Swin Transformer / ViT)
2. **Global Dependency Learning Module (GDLM)** based on Mamba / State Space Models
3. **Radiology Report Generator** (Memory-driven Transformer Decoder)

## Prerequisites

Tested and verified environment (Windows 10/11 & Linux):

- `python >= 3.9` (tested on `Python 3.9.x` and `3.10.x`)
- `torch == 2.1.2+cu121` & `torchvision == 0.16.2+cu121`
- `numpy < 2.0` (e.g., `1.26.4`)
- `timm`, `torchcam`, `yacs`, `pyyaml`, `ml-collections`, `termcolor`
- `pandas`, `scipy`, `scikit-learn`, `opencv-python`, `tqdm`, `matplotlib`, `Pillow`, `tensorboard`
- `Java JDK >= 8` (required by `meteor-1.5.jar` for METEOR evaluation)
- *(Linux CUDA only)* `causal-conv1d == 1.1.1` and `mamba-ssm` (on Windows without `nvcc`, the model automatically falls back to `nn.GRU` in `modules/gdlm.py`)

## Datasets

Two publicly available radiology report generation datasets (**IU X-Ray** and **MIMIC-CXR**) are used:

- **IU X-Ray:** Download from [Open-i](https://openi.nlm.nih.gov/faq).
- **MIMIC-CXR:** Download from [PhysioNet](https://physionet.org/content/mimic-cxr/2.0.0/).

| Dataset   |           | IU X-Ray    |           |           | MIMIC-CXR  |           |
|-----------|:---------:|:-----------:|:---------:|:---------:|:----------:|:---------:|
| Split     |  TRAIN    |     VAL     |   TEST    |   TRAIN   |    VAL     |   TEST    |
| IMAGE#    |  5,226    |     748     |   1,496   |  368,960  |   2,991    |   5,159   |
| REPORT#   |  2,770    |     395     |    790    |  222,758  |   1,808    |   3,269   |
| PATIENT#  |  2,770    |     395     |    790    |  64,586   |    500     |    293    |
| AVG.LEN   |  37.56    |    36.78    |   33.62   |   53      |   53.05    |   66.4    |

After downloading the datasets, place them inside the `data/` directory and ensure `files/iu_xray/labels.json` matches the image IDs in `annotation.json`.

## Project Structure

```text
RRG-Mamba/
├── configs/                        # Swin Transformer YAML configuration files
│   └── swin_tiny_patch4_window7_224.yaml
├── data/                           # Datasets (not tracked in Git due to size)
│   ├── iu_xray/
│   │   ├── images/
│   │   └── annotation.json
│   └── mimic_cxr/
│       ├── images/
│       └── annotation.json
├── files/                          # Multi-label supervision files
│   ├── iu_xray/
│   │   ├── annotation.json
│   │   └── labels.json
│   └── mimic_cxr/
│       └── labels_all_one.json
├── models/                         # Core RRG-Mamba model & classifier
│   ├── classifier.py
│   └── model.py
├── modules/                        # Dataloaders, GDLM, MambaIR, FBL, trainers & metrics
│   ├── Bi_direct_adapter.py
│   ├── ContraNorm.py
│   ├── att_model.py
│   ├── balanced_sampler.py
│   ├── cam.py
│   ├── cam_attn_con.py
│   ├── caption_model.py
│   ├── dataloaders.py
│   ├── datasets.py
│   ├── forebacklearning.py
│   ├── gdlm.py
│   ├── logger.py
│   ├── loss.py
│   ├── mambair.py
│   ├── metrics.py
│   ├── my_encoder_decoder.py
│   ├── old_forebacklearning.py
│   ├── optimizers.py
│   ├── optimizers_rl.py
│   ├── standard_trans.py
│   ├── tokenizers.py
│   ├── trainer.py
│   ├── utils.py
│   ├── visual_extractor.py
│   └── weighted_mesloss.py
├── pycocoevalcap/                  # BLEU, METEOR, ROUGE-L, and CIDEr evaluators
│   ├── bleu/
│   ├── cider/
│   ├── meteor/
│   │   ├── data/
│   │   │   └── paraphrase-en.gz
│   │   ├── meteor-1.5.jar
│   │   └── meteor.py
│   ├── rouge/
│   ├── tokenizer/
│   └── eval.py
├── swintrans/                      # Swin Transformer backbone (from CAMANet)
├── vit/                            # Vision Transformer backbone (from CAMANet)
├── config_swin.py                  # Swin config parser
├── main.py                         # Main training & evaluation entry point
├── run_iu.sh                       # Training script for IU X-Ray
├── run_mimic.sh                    # Training script for MIMIC-CXR
└── README.md
```

## How to Run

### 1. Environment Setup (Virtual Environment)

Create and activate an isolated Python virtual environment in the project root:

```powershell
# Windows PowerShell
python -m venv venv
.\venv\Scripts\Activate.ps1

# Upgrade pip and install PyTorch (with extended timeout for large wheel files)
python -m pip install --upgrade pip
pip install --default-timeout=1000 --retries 10 torch==2.1.2 torchvision==0.16.2 --index-url [https://download.pytorch.org/whl/cu121](https://download.pytorch.org/whl/cu121)

# Install remaining dependencies
pip install "numpy<2" timm torchcam yacs pyyaml ml-collections termcolor pandas scipy scikit-learn opencv-python tqdm matplotlib Pillow tensorboard
```

Verify CUDA and Java availability before training:
```powershell
python -c "import torch; print('CUDA:', torch.cuda.is_available())"
java -version
```

### 2. Smoke Test (1 Epoch Verification)

Run a 1-epoch verification pass to ensure data loading, forward/backward passes, and metric scoring (`BLEU`, `METEOR`, `ROUGE_L`, `CIDEr`) complete properly:

```powershell
python main.py --exp_name test_pipeline --data_dir ./data --label_path ./files/iu_xray/labels.json --dataset_name iu_xray --max_seq_length 60 --threshold 3 --batch_size 8 --num_workers 2 --epochs 1 --lr_ve 1e-3 --lr_ed 2e-3 --save_dir ./results/iu_xray --ve_name densenet121 --ed_name r2gen --cfg ./configs/swin_tiny_patch4_window7_224.yaml --early_stop 50 --weight_decay 5e-5 --optim Adam --decay_epochs 50 --warmup_epochs 0 --warmup_lr 1e-4 --lr_scheduler step --decay_rate 0.8 --seed 9233 --addcls --cls_w 1 --fbl --attn_cam --attn_method max --topk 0.25 --layer_id 2 --mse_w 0.15
```

### 3. Full Training (Reproduction)

- **On Linux:** Run `bash run_iu.sh` (IU X-Ray) or `bash run_mimic.sh` (MIMIC-CXR).
- **On Windows PowerShell (IU X-Ray, 100 epochs):**
  ```powershell
  python main.py --exp_name RRG_Mamba_iu_xray --data_dir ./data --label_path ./files/iu_xray/labels.json --dataset_name iu_xray --max_seq_length 60 --threshold 3 --batch_size 16 --num_workers 4 --epochs 100 --lr_ve 1e-3 --lr_ed 2e-3 --save_dir ./results/iu_xray --ve_name densenet121 --ed_name r2gen --cfg ./configs/swin_tiny_patch4_window7_224.yaml --early_stop 50 --weight_decay 5e-5 --optim Adam --decay_epochs 50 --warmup_epochs 0 --warmup_lr 1e-4 --lr_scheduler step --decay_rate 0.8 --seed 9233 --addcls --cls_w 1 --fbl --attn_cam --attn_method max --topk 0.25 --layer_id 2 --mse_w 0.15
  ```

Best model weights are saved to `results/iu_xray/<exp_name>/model_best.pth` and evaluation metrics are logged to `records/iu_xray/<exp_name>.csv`.

## Troubleshooting & Fixes Applied (Local Setup Log)

The following issues were encountered and resolved during local Windows reproduction:

1. **`pip` `ReadTimeoutError` when downloading PyTorch (`2.5 GB`):**
   - *Cause:* Default 15-second socket timeout drops slow connections while downloading `torch-2.1.2+cu121`.
   - *Fix:* Install inside a local `venv` with `--default-timeout=1000 --retries 10` (or download the `.whl` manually and install offline).
2. **`error: the following arguments are required: --cfg`:**
   - *Cause:* `--cfg` is mandatory in `modules/utils.py` (even when checking arguments).
   - *Fix:* Always pass `--cfg ./configs/swin_tiny_patch4_window7_224.yaml`.
3. **`ValueError: prefetch_factor option could only be specified in multiprocessing` (`--num_workers 0`):**
   - *Cause:* PyTorch 2.1 forbids non-`None` `prefetch_factor` when `num_workers == 0`.
   - *Fix:* Updated `modules/dataloaders.py` to use `'prefetch_factor': 2 if self.num_workers > 0 else None`.
4. **`UnboundLocalError: local variable 'm_feats_1' referenced before assignment` (`models/model.py`):**
   - *Cause:* A leftover `torch.mean(torch.cat((m_feats_1...)))` line existed before the `if images.ndim == 5:` branch.
   - *Fix:* Removed the duplicate line so `m_feats_1` and `m_feats_2` are computed cleanly inside the 5D tensor branch.
5. **METEOR Java Subprocess Crash (`BrokenPipeError` / `OSError` in `pycocoevalcap/meteor/meteor.py`):**
   - *Cause:* `pycocoevalcap/meteor/data/paraphrase-en.gz` was missing from the repository, causing `meteor-1.5.jar` to exit immediately with `FileNotFoundException`.
   - *Fix:* Added `pycocoevalcap/meteor/data/paraphrase-en.gz` and set `encoding='utf-8'` with `-Xmx1G` in `pycocoevalcap/meteor/meteor.py` (with an optional `nltk` fallback in `modules/metrics.py`).

## Acknowledgement

We sincerely thank [R2Gen](https://github.com/cuhksz-nlp/R2Gen) and the original [RRG-Mamba](https://github.com/Eleanorhxd/RRG-Mamba) authors.
