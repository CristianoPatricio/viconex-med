#!/bin/bash
GPU_ID="$1"

####################################
# PH2
####################################

# PH2 - ViConEx Hybrid  [Done]
CUDA_VISIBLE_DEVICES=$GPU_ID WANDB_MODE=offline python main.py experiment=ViConEx_Hybrid/SYNSKIN_PH2 seed=3141 onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Hybrid_SynSkin_PH2_GMP_Seed_3141/ViConEx_Hybrid_SkinLesionDataModule_ViConEx_Hybrid_SynSkin_PH2_GMP_Seed_3141__2025-08-05_11-04-10
CUDA_VISIBLE_DEVICES=$GPU_ID WANDB_MODE=offline python main.py experiment=ViConEx_Hybrid/SYNSKIN_PH2 seed=2718 onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Hybrid_SynSkin_PH2_GMP_Seed_2718/ViConEx_Hybrid_SkinLesionDataModule_ViConEx_Hybrid_SynSkin_PH2_GMP_Seed_2718__2025-08-05_11-07-52
CUDA_VISIBLE_DEVICES=$GPU_ID WANDB_MODE=offline python main.py experiment=ViConEx_Hybrid/SYNSKIN_PH2 seed=1618 onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Hybrid_SynSkin_PH2_GMP_Seed_1618/ViConEx_Hybrid_SkinLesionDataModule_ViConEx_Hybrid_SynSkin_PH2_GMP_Seed_1618__2025-08-05_19-44-21

# PH2 - Baseline + SynSkin [Done]
CUDA_VISIBLE_DEVICES=$GPU_ID WANDB_MODE=offline python main.py experiment=ViConEx_Baseline/SYNSKIN_PH2 seed=3141 onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/SYNSKIN_PH2_ViConEx_GMP_LCls_LPatch/VisXplain_SkinLesionDataModule_SYNSKIN_PH2_ViConEx_GMP_LCls_LPatch__2025-07-25_11-45-00
CUDA_VISIBLE_DEVICES=$GPU_ID WANDB_MODE=offline python main.py experiment=ViConEx_Baseline/SYNSKIN_PH2 seed=2718 onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/SYNSKIN_PH2_ViConEx_Baseline_GMP_Seed_2718/VisXplain_SkinLesionDataModule_SYNSKIN_PH2_ViConEx_Baseline_GMP_Seed_2718__2025-08-02_10-17-51
CUDA_VISIBLE_DEVICES=$GPU_ID WANDB_MODE=offline python main.py experiment=ViConEx_Baseline/SYNSKIN_PH2 seed=1618 onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/SYNSKIN_PH2_ViConEx_Baseline_GMP_Seed_1618/VisXplain_SkinLesionDataModule_SYNSKIN_PH2_ViConEx_Baseline_GMP_Seed_1618__2025-08-02_10-20-00

# PH2 - Baseline [Done]
CUDA_VISIBLE_DEVICES=1 WANDB_MODE=offline python main.py experiment=ViConEx_Baseline/PH2_VisXplain seed=3141 name=PH2_ViConEx_Baseline_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/PH2_ViConEx_GMP_Split_Losses/VisXplain_SkinLesionDataModule_PH2_ViConEx_GMP_Split_Losses__2025-07-25_08-53-53
CUDA_VISIBLE_DEVICES=2 WANDB_MODE=offline python main.py experiment=ViConEx_Baseline/PH2 seed=2718 name=PH2_ViConEx_Baseline_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/PH2_ViConEx_Baseline_GMP_Seed_2718/VisXplain_SkinLesionDataModule_PH2_ViConEx_Baseline_GMP_Seed_2718__2025-08-02_10-05-37
CUDA_VISIBLE_DEVICES=2 WANDB_MODE=offline python main.py experiment=ViConEx_Baseline/PH2 seed=1618 name=PH2_ViConEx_Baseline_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/PH2_ViConEx_Baseline_GMP_Seed_1618/VisXplain_SkinLesionDataModule_PH2_ViConEx_Baseline_GMP_Seed_1618__2025-08-02_10-07-12

# PH2 - Cross-Fusion Visual-Text [Done]
CUDA_VISIBLE_DEVICES=0 WANDB_MODE=offline python main.py experiment=ViConEx_Joint/SYNSKIN_PH2 seed=3141 name=SYNSKIN_PH2_ViConEx_Joint_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Joint_SynSkin_PH2_GMP_Seed_3141/ViConEx_Joint_SkinLesionDataModule_ViConEx_Joint_SynSkin_PH2_GMP_Seed_3141__2025-08-04_10-23-00
CUDA_VISIBLE_DEVICES=0 WANDB_MODE=offline python main.py experiment=ViConEx_Joint/SYNSKIN_PH2 seed=2718 name=SYNSKIN_PH2_ViConEx_Joint_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Joint_SynSkin_PH2_GMP_Seed_2718/ViConEx_Joint_SkinLesionDataModule_ViConEx_Joint_SynSkin_PH2_GMP_Seed_2718__2025-08-04_10-31-31
CUDA_VISIBLE_DEVICES=0 WANDB_MODE=offline python main.py experiment=ViConEx_Joint/SYNSKIN_PH2 seed=1618 name=SYNSKIN_PH2_ViConEx_Joint_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Joint_SynSkin_PH2_GMP_Seed_1618/ViConEx_Joint_SkinLesionDataModule_ViConEx_Joint_SynSkin_PH2_GMP_Seed_1618__2025-08-04_18-33-31

# PH2 - Text-Guided Concepts [Done]
CUDA_VISIBLE_DEVICES=2 WANDB_MODE=offline python main.py experiment=ViConEx_Text_Guided_Concepts/SYNSKIN_PH2 seed=3141 name=SYNSKIN_PH2_ViConEx_Text_Guided_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Multimodal_SynSkin_PH2_GMP/ViConEx_SkinLesionDataModule_ViConEx_Multimodal_SynSkin_PH2_GMP__2025-07-28_14-37-29
CUDA_VISIBLE_DEVICES=2 WANDB_MODE=offline python main.py experiment=ViConEx_Text_Guided_Concepts/SYNSKIN_PH2 seed=2718 name=SYNSKIN_PH2_ViConEx_Text_Guided_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Multimodal_SynSkin_PH2_Seed_2718/ViConEx_SkinLesionDataModule_ViConEx_Multimodal_SynSkin_PH2_Seed_2718__2025-08-01_15-00-30
CUDA_VISIBLE_DEVICES=2 WANDB_MODE=offline python main.py experiment=ViConEx_Text_Guided_Concepts/SYNSKIN_PH2 seed=1618 name=SYNSKIN_PH2_ViConEx_Text_Guided_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Multimodal_SynSkin_PH2_Seed_1618/ViConEx_SkinLesionDataModule_ViConEx_Multimodal_SynSkin_PH2_Seed_1618__2025-08-01_21-13-10

# PH2 - Hybrid Optimal Weights Without LW
CUDA_VISIBLE_DEVICES=2 WANDB_MODE=offline python main.py experiment=ViConEx_Hybrid/SYNSKIN_PH2 seed=3141 name=SYNSKIN_PH2_ViConEx_Hybrid_Optimal_Hyper_Without_LW model.cfg.learnable_weight_tokens=False
CUDA_VISIBLE_DEVICES=2 WANDB_MODE=offline python main.py experiment=ViConEx_Hybrid/SYNSKIN_PH2 seed=2718 name=SYNSKIN_PH2_ViConEx_Hybrid_Optimal_Hyper_Without_LW model.cfg.learnable_weight_tokens=False
CUDA_VISIBLE_DEVICES=2 WANDB_MODE=offline python main.py experiment=ViConEx_Hybrid/SYNSKIN_PH2 seed=1618 name=SYNSKIN_PH2_ViConEx_Hybrid_Optimal_Hyper_Without_LW model.cfg.learnable_weight_tokens=False


####################################

####################################
# Derm7pt
####################################

# Derm7pt - ViConEx Hybrid [Done]
CUDA_VISIBLE_DEVICES=$GPU_ID WANDB_MODE=offline python main.py experiment=ViConEx_Hybrid/SYNSKIN_Derm7pt seed=3141 onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Hybrid_SynSkin_Derm7pt_GMP_Weighted_Tokens_Optimal_Hyper_Seed_3141/ViConEx_Hybrid_SkinLesionDataModule_ViConEx_Hybrid_SynSkin_Derm7pt_GMP_Weighted_Tokens_Optimal_Hyper_Seed_3141__2025-08-21_08-49-37
CUDA_VISIBLE_DEVICES=$GPU_ID WANDB_MODE=offline python main.py experiment=ViConEx_Hybrid/SYNSKIN_Derm7pt seed=2718 onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Hybrid_SynSkin_Derm7pt_GMP_Weighted_Tokens_Optimal_Hyper_Seed_2718/ViConEx_Hybrid_SkinLesionDataModule_ViConEx_Hybrid_SynSkin_Derm7pt_GMP_Weighted_Tokens_Optimal_Hyper_Seed_2718__2025-08-21_11-13-40
CUDA_VISIBLE_DEVICES=$GPU_ID WANDB_MODE=offline python main.py experiment=ViConEx_Hybrid/SYNSKIN_Derm7pt seed=1618 onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Hybrid_SynSkin_Derm7pt_GMP_Weighted_Tokens_Optimal_Hyper_Seed_1618/ViConEx_Hybrid_SkinLesionDataModule_ViConEx_Hybrid_SynSkin_Derm7pt_GMP_Weighted_Tokens_Optimal_Hyper_Seed_1618__2025-08-21_14-31-55

# Derm7pt - Baseline + SynSkin [Done]
CUDA_VISIBLE_DEVICES=$GPU_ID WANDB_MODE=offline python main.py experiment=ViConEx_Baseline/SYNSKIN_Derm7pt seed=3141 onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/SYNSKIN_Derm7pt_ViConEx_GMP_LCls_LPatch/VisXplain_SkinLesionDataModule_SYNSKIN_Derm7pt_ViConEx_GMP_LCls_LPatch__2025-07-23_16-53-05 name=SYNSKIN_Derm7pt_ViConEx_Baseline_XAI_Metrics
CUDA_VISIBLE_DEVICES=$GPU_ID WANDB_MODE=offline python main.py experiment=ViConEx_Baseline/SYNSKIN_Derm7pt seed=2718 onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/SYNSKIN_Derm7pt_ViConEx_Baseline_GMP_Seed_2718/VisXplain_SkinLesionDataModule_SYNSKIN_Derm7pt_ViConEx_Baseline_GMP_Seed_2718__2025-08-02_10-17-36 name=SYNSKIN_Derm7pt_ViConEx_Baseline_XAI_Metrics
CUDA_VISIBLE_DEVICES=$GPU_ID WANDB_MODE=offline python main.py experiment=ViConEx_Baseline/SYNSKIN_Derm7pt seed=1628 onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/SYNSKIN_Derm7pt_ViConEx_Baseline_GMP_Seed_1618/VisXplain_SkinLesionDataModule_SYNSKIN_Derm7pt_ViConEx_Baseline_GMP_Seed_1618__2025-08-02_10-20-54 name=SYNSKIN_Derm7pt_ViConEx_Baseline_XAI_Metrics

# Derm7pt - Baseline [Done]
CUDA_VISIBLE_DEVICES=1 WANDB_MODE=offline python main.py experiment=ViConEx_Baseline/Derm7pt_ViConEx seed=3141 name=Derm7pt_ViConEx_Baseline_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/Derm7pt_ViConEx_Baseline_GMP_Seed_3141/VisXplain_SkinLesionDataModule_Derm7pt_ViConEx_GMP_LCls_LPatch__2025-07-16_15-37-07
CUDA_VISIBLE_DEVICES=1 WANDB_MODE=offline python main.py experiment=ViConEx_Baseline/Derm7pt seed=2718 name=Derm7pt_ViConEx_Baseline_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/Derm7pt_ViConEx_Baseline_GMP_Seed_2718/VisXplain_SkinLesionDataModule_Derm7pt_ViConEx_Baseline_GMP_Seed_2718__2025-08-02_09-56-10
CUDA_VISIBLE_DEVICES=1 WANDB_MODE=offline python main.py experiment=ViConEx_Baseline/Derm7pt seed=1618 name=Derm7pt_ViConEx_Baseline_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/Derm7pt_ViConEx_Baseline_GMP_Seed_1618/VisXplain_SkinLesionDataModule_Derm7pt_ViConEx_Baseline_GMP_Seed_1618__2025-08-02_10-07-03

# Derm7pt - Cross-Fusion Visual-Text [Done]
CUDA_VISIBLE_DEVICES=0 WANDB_MODE=offline python main.py experiment=ViConEx_Joint/SYNSKIN_Derm7pt seed=3141 name=SYNSKIN_Derm7pt_ViConEx_Joint_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Joint_SynSkin_Derm7pt_GMP_Seed_3141/ViConEx_Joint_SkinLesionDataModule_ViConEx_Joint_SynSkin_Derm7pt_GMP_Seed_3141__2025-08-04_10-22-09
CUDA_VISIBLE_DEVICES=0 WANDB_MODE=offline python main.py experiment=ViConEx_Joint/SYNSKIN_Derm7pt seed=2718 name=SYNSKIN_Derm7pt_ViConEx_Joint_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Joint_SynSkin_Derm7pt_GMP_Seed_2718/ViConEx_Joint_SkinLesionDataModule_ViConEx_Joint_SynSkin_Derm7pt_GMP_Seed_2718__2025-08-04_10-30-23
CUDA_VISIBLE_DEVICES=0 WANDB_MODE=offline python main.py experiment=ViConEx_Joint/SYNSKIN_Derm7pt seed=1618 name=SYNSKIN_Derm7pt_ViConEx_Joint_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Joint_SynSkin_Derm7pt_GMP_Seed_1618/ViConEx_Joint_SkinLesionDataModule_ViConEx_Joint_SynSkin_Derm7pt_GMP_Seed_1618__2025-08-04_18-33-19

# Derm7pt - Text-Guided Concepts [Done]
CUDA_VISIBLE_DEVICES=1 WANDB_MODE=offline python main.py experiment=ViConEx_Text_Guided_Concepts/SYNSKIN_Derm7pt seed=3141 name=SYNSKIN_Derm7pt_ViConEx_Text_Guided_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Multimodal_SynSkin_Derm7pt_GMP/ViConEx_SkinLesionDataModule_ViConEx_Multimodal_SynSkin_Derm7pt_GMP__2025-07-29_14-51-30
CUDA_VISIBLE_DEVICES=1 WANDB_MODE=offline python main.py experiment=ViConEx_Text_Guided_Concepts/SYNSKIN_Derm7pt seed=2718 name=SYNSKIN_Derm7pt_ViConEx_Text_Guided_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Multimodal_SynSkin_Derm7pt_GMP_Seed_2718/ViConEx_SkinLesionDataModule_ViConEx_Multimodal_SynSkin_Derm7pt_GMP_Seed_2718__2025-08-01_14-59-40
CUDA_VISIBLE_DEVICES=1 WANDB_MODE=offline python main.py experiment=ViConEx_Text_Guided_Concepts/SYNSKIN_Derm7pt seed=1618 name=SYNSKIN_Derm7pt_ViConEx_Text_Guided_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Multimodal_SynSkin_Derm7pt_GMP_Seed_1618/ViConEx_SkinLesionDataModule_ViConEx_Multimodal_SynSkin_Derm7pt_GMP_Seed_1618__2025-08-01_21-13-04

# Derm7pt - Hybrid [Done]
CUDA_VISIBLE_DEVICES=2 WANDB_MODE=offline python main.py experiment=ViConEx_Hybrid/SYNSKIN_Derm7pt seed=3141 name=SYNSKIN_Derm7pt_ViConEx_Hybrid_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Hybrid_SynSkin_Derm7pt_GMP_Seed_3141/ViConEx_Hybrid_SkinLesionDataModule_ViConEx_Hybrid_SynSkin_Derm7pt_GMP_Seed_3141__2025-08-05_11-03-24 model.cfg.learnable_weight_tokens=False
CUDA_VISIBLE_DEVICES=2 WANDB_MODE=offline python main.py experiment=ViConEx_Hybrid/SYNSKIN_Derm7pt seed=2718 name=SYNSKIN_Derm7pt_ViConEx_Hybrid_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Hybrid_SynSkin_Derm7pt_GMP_Seed_2718/ViConEx_Hybrid_SkinLesionDataModule_ViConEx_Hybrid_SynSkin_Derm7pt_GMP_Seed_2718__2025-08-05_11-07-00 model.cfg.learnable_weight_tokens=False
CUDA_VISIBLE_DEVICES=2 WANDB_MODE=offline python main.py experiment=ViConEx_Hybrid/SYNSKIN_Derm7pt seed=1618 name=SYNSKIN_Derm7pt_ViConEx_Hybrid_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Hybrid_SynSkin_Derm7pt_GMP_Seed_1618/ViConEx_Hybrid_SkinLesionDataModule_ViConEx_Hybrid_SynSkin_Derm7pt_GMP_Seed_1618__2025-08-05_19-44-14 model.cfg.learnable_weight_tokens=False

# Derm7pt - Hybrid + Optimal Hyper [Not started]
CUDA_VISIBLE_DEVICES=1 WANDB_MODE=offline python main.py experiment=ViConEx_Hybrid/SYNSKIN_Derm7pt seed=3141 name=SYNSKIN_Derm7pt_ViConEx_Hybrid_Optimal_Hyper_Without_LW model.cfg.learnable_weight_tokens=False
CUDA_VISIBLE_DEVICES=1 WANDB_MODE=offline python main.py experiment=ViConEx_Hybrid/SYNSKIN_Derm7pt seed=2718 name=SYNSKIN_Derm7pt_ViConEx_Hybrid_Optimal_Hyper_Without_LW model.cfg.learnable_weight_tokens=False
CUDA_VISIBLE_DEVICES=1 WANDB_MODE=offline python main.py experiment=ViConEx_Hybrid/SYNSKIN_Derm7pt seed=1618 name=SYNSKIN_Derm7pt_ViConEx_Hybrid_Optimal_Hyper_Without_LW model.cfg.learnable_weight_tokens=False

####################################

####################################
# HAM10000
####################################

# HAM10000 - ViConEx Hybrid 
CUDA_VISIBLE_DEVICES=$GPU_ID WANDB_MODE=offline python main.py experiment=ViConEx_Hybrid/SYNSKIN_HAM10000 seed=3141 onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Hybrid_SynSkin_HAM10000_GMP_Weighted_Tokens_Optimal_Hyper_Seed_3141/ViConEx_Hybrid_SkinLesionDataModule_ViConEx_Hybrid_SynSkin_HAM10000_GMP_Weighted_Tokens_Optimal_Hyper_Seed_3141__2025-08-22_08-30-03 name=ViConEx_Hybrid_SynSkin_HAM10000_XAI_Metrics
CUDA_VISIBLE_DEVICES=$GPU_ID WANDB_MODE=offline python main.py experiment=ViConEx_Hybrid/SYNSKIN_HAM10000 seed=2718 onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Hybrid_SynSkin_HAM10000_GMP_Weighted_Tokens_Optimal_Hyper_Seed_2718/ViConEx_Hybrid_SkinLesionDataModule_ViConEx_Hybrid_SynSkin_HAM10000_GMP_Weighted_Tokens_Optimal_Hyper_Seed_2718__2025-08-22_11-26-31 name=ViConEx_Hybrid_SynSkin_HAM10000_XAI_Metrics
CUDA_VISIBLE_DEVICES=$GPU_ID WANDB_MODE=offline python main.py experiment=ViConEx_Hybrid/SYNSKIN_HAM10000 seed=1618 onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Hybrid_SynSkin_HAM10000_GMP_Weighted_Tokens_Optimal_Hyper_Seed_1618/ViConEx_Hybrid_SkinLesionDataModule_ViConEx_Hybrid_SynSkin_HAM10000_GMP_Weighted_Tokens_Optimal_Hyper_Seed_1618__2025-08-22_14-41-20 name=ViConEx_Hybrid_SynSkin_HAM10000_XAI_Metrics

# HAM10000 - Baseline + SynSkin
CUDA_VISIBLE_DEVICES=$GPU_ID WANDB_MODE=offline python main.py experiment=ViConEx_Baseline/SYNSKIN_HAM10000 seed=3141 onlyEval=True name=ViConEx_Baseline_SynSkin_HAM10000_XAI_Metrics load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/SYNSKIN_HAM10000_ViConEx_GMP_LCls_LPatch/VisXplain_SkinLesionDataModule_SYNSKIN_HAM10000_ViConEx_GMP_LCls_LPatch__2025-07-23_16-25-10
CUDA_VISIBLE_DEVICES=$GPU_ID WANDB_MODE=offline python main.py experiment=ViConEx_Baseline/SYNSKIN_HAM10000 seed=2718 onlyEval=True name=ViConEx_Baseline_SynSkin_HAM10000_XAI_Metrics load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/SYNSKIN_HAM10000_ViConEx_Baseline_GMP_Seed_2718/VisXplain_SkinLesionDataModule_SYNSKIN_HAM10000_ViConEx_Baseline_GMP_Seed_2718__2025-08-02_10-17-22
CUDA_VISIBLE_DEVICES=$GPU_ID WANDB_MODE=offline python main.py experiment=ViConEx_Baseline/SYNSKIN_HAM10000 seed=1618 onlyEval=True name=ViConEx_Baseline_SynSkin_HAM10000_XAI_Metrics load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/SYNSKIN_HAM10000_ViConEx_Baseline_GMP_Seed_1618/VisXplain_SkinLesionDataModule_SYNSKIN_HAM10000_ViConEx_Baseline_GMP_Seed_1618__2025-08-02_10-19-32

# HAM10000 - Baseline
CUDA_VISIBLE_DEVICES=0 WANDB_MODE=offline python main.py experiment=ViConEx_Baseline/HAM10000_ViConEx seed=3141 name=HAM10000_ViConEx_Baseline_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/HAM10000_ViConEx_Baseline_GMP_Ssed_3141/VisXplain_SkinLesionDataModule_HAM10000_ViConEx_GMP_LCls_LPatch__2025-07-16_09-52-07
CUDA_VISIBLE_DEVICES=0 WANDB_MODE=offline python main.py experiment=ViConEx_Baseline/HAM10000 seed=2718 name=HAM10000_ViConEx_Baseline_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/HAM10000_ViConEx_Baseline_GMP_Seed_2718/VisXplain_SkinLesionDataModule_HAM10000_ViConEx_Baseline_GMP_Seed_2718__2025-08-02_09-56-01 
CUDA_VISIBLE_DEVICES=0 WANDB_MODE=offline python main.py experiment=ViConEx_Baseline/HAM10000 seed=1618 name=HAM10000_ViConEx_Baseline_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/HAM10000_ViConEx_Baseline_GMP_Seed_1618/VisXplain_SkinLesionDataModule_HAM10000_ViConEx_Baseline_GMP_Seed_1618__2025-08-02_10-06-57

# HAM10000 - Cross-Fusion Visual-Text [Done]
CUDA_VISIBLE_DEVICES=2 WANDB_MODE=offline python main.py experiment=ViConEx_Joint/SYNSKIN_HAM10000 seed=3141 name=SYNSKIN_HAM10000_ViConEx_Joint_XAI_Metrics onlyEval=True  load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Joint_SynSkin_HAM10000_GMP_Seed_3141/ViConEx_Joint_SkinLesionDataModule_ViConEx_Joint_SynSkin_HAM10000_GMP_Seed_3141__2025-08-04_10-20-53
CUDA_VISIBLE_DEVICES=2 WANDB_MODE=offline python main.py experiment=ViConEx_Joint/SYNSKIN_HAM10000 seed=2718 name=SYNSKIN_HAM10000_ViConEx_Joint_XAI_Metrics onlyEval=True  load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Joint_SynSkin_HAM10000_GMP_Seed_2718/ViConEx_Joint_SkinLesionDataModule_ViConEx_Joint_SynSkin_HAM10000_GMP_Seed_2718__2025-08-04_10-27-57
CUDA_VISIBLE_DEVICES=2 WANDB_MODE=offline python main.py experiment=ViConEx_Joint/SYNSKIN_HAM10000 seed=1618 name=SYNSKIN_HAM10000_ViConEx_Joint_XAI_Metrics onlyEval=True  load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Joint_SynSkin_HAM10000_GMP_Seed_1618/ViConEx_Joint_SkinLesionDataModule_ViConEx_Joint_SynSkin_HAM10000_GMP_Seed_1618__2025-08-04_18-33-04

# HAM10000 - Text-Guided Concepts [Done]
CUDA_VISIBLE_DEVICES=1 WANDB_MODE=offline python main.py experiment=ViConEx_Text_Guided_Concepts/SYNSKIN_HAM10000 seed=3141 name=SYNSKIN_HAM10000_ViConEx_Text_Guided_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Multimodal_SynSkin_HAM10000_GMP/ViConEx_SkinLesionDataModule_ViConEx_Multimodal_SynSkin_HAM10000_GMP__2025-07-29_10-23-48
CUDA_VISIBLE_DEVICES=1 WANDB_MODE=offline python main.py experiment=ViConEx_Text_Guided_Concepts/SYNSKIN_HAM10000 seed=2718 name=SYNSKIN_HAM10000_ViConEx_Text_Guided_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Multimodal_SynSkin_HAM10000_GMP_Seed_2718/ViConEx_SkinLesionDataModule_ViConEx_Multimodal_SynSkin_HAM10000_GMP_Seed_2718__2025-08-01_14-58-44
CUDA_VISIBLE_DEVICES=1 WANDB_MODE=offline python main.py experiment=ViConEx_Text_Guided_Concepts/SYNSKIN_HAM10000 seed=1618 name=SYNSKIN_HAM10000_ViConEx_Text_Guided_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Multimodal_SynSkin_HAM10000_GMP_Seed_1618/ViConEx_SkinLesionDataModule_ViConEx_Multimodal_SynSkin_HAM10000_GMP_Seed_1618__2025-08-01_21-12-58

# HAM10000 - Hybrid
CUDA_VISIBLE_DEVICES=0 WANDB_MODE=offline python main.py experiment=ViConEx_Hybrid/SYNSKIN_HAM10000 seed=3141 name=SYNSKIN_HAM10000_ViConEx_Hybrid_XAI_Metrics onlyEval=True model.cfg.learnable_weight_tokens=False load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Hybrid_SynSkin_HAM10000_GMP_Seed_3141/ViConEx_Hybrid_SkinLesionDataModule_ViConEx_Hybrid_SynSkin_HAM10000_GMP_Seed_3141__2025-08-05_11-02-38
CUDA_VISIBLE_DEVICES=0 WANDB_MODE=offline python main.py experiment=ViConEx_Hybrid/SYNSKIN_HAM10000 seed=2718 name=SYNSKIN_HAM10000_ViConEx_Hybrid_XAI_Metrics onlyEval=True model.cfg.learnable_weight_tokens=False load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Hybrid_SynSkin_HAM10000_GMP_Seed_2718/ViConEx_Hybrid_SkinLesionDataModule_ViConEx_Hybrid_SynSkin_HAM10000_GMP_Seed_2718__2025-08-05_11-06-06
CUDA_VISIBLE_DEVICES=0 WANDB_MODE=offline python main.py experiment=ViConEx_Hybrid/SYNSKIN_HAM10000 seed=1618 name=SYNSKIN_HAM10000_ViConEx_Hybrid_XAI_Metrics onlyEval=True model.cfg.learnable_weight_tokens=False load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Hybrid_SynSkin_HAM10000_GMP_Seed_1618/ViConEx_Hybrid_SkinLesionDataModule_ViConEx_Hybrid_SynSkin_HAM10000_GMP_Seed_1618__2025-08-05_19-44-05

# HAM10000 - Hybrid + Optimal Hyper
CUDA_VISIBLE_DEVICES=1 WANDB_MODE=offline python main.py experiment=ViConEx_Hybrid/SYNSKIN_HAM10000 seed=3141 name=SYNSKIN_HAM10000_ViConEx_Hybrid_Optimal_Hyper_Without_LW model.cfg.learnable_weight_tokens=False
CUDA_VISIBLE_DEVICES=1 WANDB_MODE=offline python main.py experiment=ViConEx_Hybrid/SYNSKIN_HAM10000 seed=2718 name=SYNSKIN_HAM10000_ViConEx_Hybrid_Optimal_Hyper_Without_LW model.cfg.learnable_weight_tokens=False
CUDA_VISIBLE_DEVICES=1 WANDB_MODE=offline python main.py experiment=ViConEx_Hybrid/SYNSKIN_HAM10000 seed=1618 name=SYNSKIN_HAM10000_ViConEx_Hybrid_Optimal_Hyper_Without_LW model.cfg.learnable_weight_tokens=False



####################################

####################################
# ISIC2018
####################################

# ISIC2018 - Baseline [Done]
CUDA_VISIBLE_DEVICES=1 WANDB_MODE=offline python main.py experiment=ViConEx_Baseline/ISIC2018_ViConEx seed=3141 name=ISIC2018_ViConEx_Baseline_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ISIC2018_ViConEx_Baseline_GMP_Seed_3141/VisXplain_SkinLesionDataModule_ISIC2018_ViConEx_GMP_LCls_LPatch__2025-07-12_17-14-57
CUDA_VISIBLE_DEVICES=0 WANDB_MODE=offline python main.py experiment=ViConEx_Baseline/ISIC2018 seed=2718 name=ISIC2018_ViConEx_Baseline_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ISIC2018_ViConEx_Baseline_GMP_Seed_2718/VisXplain_SkinLesionDataModule_ISIC2018_ViConEx_Baseline_GMP_Seed_2718__2025-08-01_21-53-50
CUDA_VISIBLE_DEVICES=0 WANDB_MODE=offline python main.py experiment=ViConEx_Baseline/ISIC2018 seed=1618 name=ISIC2018_ViConEx_Baseline_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ISIC2018_ViConEx_Baseline_GMP_Seed_1618/VisXplain_SkinLesionDataModule_ISIC2018_ViConEx_Baseline_GMP_Seed_1618__2025-08-01_22-00-35

# ISIC2018 - Cross-Fusion Visual-Text [Done]
CUDA_VISIBLE_DEVICES=1 WANDB_MODE=offline python main.py experiment=ViConEx_Joint/ISIC2018 seed=3141 name=ISIC2018_ViConEx_Joint_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Joint_ISIC2018_GMP_Seed_3141/ViConEx_Joint_SkinLesionDataModule_ViConEx_Joint_ISIC2018_GMP_Seed_3141__2025-08-04_10-23-54
CUDA_VISIBLE_DEVICES=1 WANDB_MODE=offline python main.py experiment=ViConEx_Joint/ISIC2018 seed=2718 name=ISIC2018_ViConEx_Joint_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Joint_ISIC2018_GMP_Seed_2718/ViConEx_Joint_SkinLesionDataModule_ViConEx_Joint_ISIC2018_GMP_Seed_2718__2025-08-04_10-32-56
CUDA_VISIBLE_DEVICES=1 WANDB_MODE=offline python main.py experiment=ViConEx_Joint/ISIC2018 seed=1618 name=ISIC2018_ViConEx_Joint_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Joint_ISIC2018_GMP_Seed_1618/ViConEx_Joint_SkinLesionDataModule_ViConEx_Joint_ISIC2018_GMP_Seed_1618__2025-08-04_18-34-20

# ISIC2018 - Text-Guided Concepts [Done]
CUDA_VISIBLE_DEVICES=2 WANDB_MODE=offline python main.py experiment=ViConEx_Text_Guided_Concepts/ISIC2018 seed=3141 name=ISIC2018_ViConEx_Text_Guided_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Multimodal_ISIC2018_GMP/ViConEx_SkinLesionDataModule_ViConEx_Multimodal_ISIC2018_GMP__2025-07-29_15-37-51
CUDA_VISIBLE_DEVICES=2 WANDB_MODE=offline python main.py experiment=ViConEx_Text_Guided_Concepts/ISIC2018 seed=2718 name=ISIC2018_ViConEx_Text_Guided_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Multimodal_ISIC2018_GMP_Seed_2718/ViConEx_SkinLesionDataModule_ViConEx_Multimodal_ISIC2018_GMP_Seed_2718__2025-08-01_15-02-29
CUDA_VISIBLE_DEVICES=2 WANDB_MODE=offline python main.py experiment=ViConEx_Text_Guided_Concepts/ISIC2018 seed=1618 name=ISIC2018_ViConEx_Text_Guided_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Multimodal_ISIC2018_GMP_Seed_1618/ViConEx_SkinLesionDataModule_ViConEx_Multimodal_ISIC2018_GMP_Seed_1618__2025-08-01_21-13-25

# ISIC2018 - ViConEx Hybrid [Done]
CUDA_VISIBLE_DEVICES=0 WANDB_MODE=offline python main.py experiment=ViConEx_Hybrid/ISIC2018 seed=3141 name=ViConEx_Hybrid_ISIC2018_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Full_ISIC2018_GMP_Seed_3141/ViConEx_Full_SkinLesionDataModule_ViConEx_Full_ISIC2018_GMP_Seed_3141__2025-08-03_10-15-06
CUDA_VISIBLE_DEVICES=0 WANDB_MODE=offline python main.py experiment=ViConEx_Hybrid/ISIC2018 seed=2718 name=ViConEx_Hybrid_ISIC2018_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Full_ISIC2018_GMP_Seed_2718/ViConEx_Full_SkinLesionDataModule_ViConEx_Full_ISIC2018_GMP_Seed_2718__2025-08-03_10-16-26
CUDA_VISIBLE_DEVICES=0 WANDB_MODE=offline python main.py experiment=ViConEx_Hybrid/ISIC2018 seed=1618 name=ViConEx_Hybrid_ISIC2018_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Full_ISIC2018_GMP_Seed_1618/ViConEx_Full_SkinLesionDataModule_ViConEx_Full_ISIC2018_GMP_Seed_1618__2025-08-03_10-17-36

# ISIC2018 - ViConEx Hybrid - Optimal Hyper [Done]
CUDA_VISIBLE_DEVICES=1 WANDB_MODE=offline python main.py experiment=ViConEx_Hybrid/ISIC2018 seed=3141 name=ViConEx_Hybrid_ISIC2018_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Hybrid_ISIC2018_GMP_Optimal_Hyper_3141/ViConEx_Hybrid_SkinLesionDataModule_ViConEx_Hybrid_ISIC2018_GMP_Optimal_Hyper_3141__2025-08-24_09-14-17
CUDA_VISIBLE_DEVICES=1 WANDB_MODE=offline python main.py experiment=ViConEx_Hybrid/ISIC2018 seed=2718 name=ViConEx_Hybrid_ISIC2018_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Hybrid_ISIC2018_GMP_Optimal_Hyper_2718/ViConEx_Hybrid_SkinLesionDataModule_ViConEx_Hybrid_ISIC2018_GMP_Optimal_Hyper_2718__2025-08-24_17-22-38
CUDA_VISIBLE_DEVICES=1 WANDB_MODE=offline python main.py experiment=ViConEx_Hybrid/ISIC2018 seed=1618 name=ViConEx_Hybrid_ISIC2018_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Hybrid_ISIC2018_GMP_Optimal_Hyper_1618/ViConEx_Hybrid_SkinLesionDataModule_ViConEx_Hybrid_ISIC2018_GMP_Optimal_Hyper_1618_name-ViConEx_Hybrid_ISIC2018_GMP_Optimal_Hyper_1618_seed-1618_2025-08-25_08-26-26

####################################


####################################
# DDR
####################################

# DDR - Baseline  [Done]
CUDA_VISIBLE_DEVICES=1 WANDB_MODE=offline python main.py experiment=ViConEx_Baseline/DDR_ViConEx seed=3141 name=DDR_ViConEx_Baseline_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/DDR_ViConEx_GMP_LCls_LPatch/VisXplain_SkinLesionDataModule_DDR_ViConEx_GMP_LCls_LPatch__2025-07-16_15-52-06
CUDA_VISIBLE_DEVICES=0 WANDB_MODE=offline python main.py experiment=ViConEx_Baseline/DDR seed=2718 name=DDR_ViConEx_Baseline_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/DDR_ViConEx_Baseline_GMP_Seed_2718/VisXplain_SkinLesionDataModule_DDR_ViConEx_Baseline_GMP_Seed_2718__2025-08-01_21-56-27
CUDA_VISIBLE_DEVICES=2 WANDB_MODE=offline python main.py experiment=ViConEx_Baseline/DDR seed=1618 name=DDR_ViConEx_Baseline_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/DDR_ViConEx_Baseline_GMP_Seed_1618/VisXplain_SkinLesionDataModule_DDR_ViConEx_Baseline_GMP_Seed_1618__2025-08-01_22-00-48

# DDR - ViConEx Hybrid  [Done]
CUDA_VISIBLE_DEVICES=0 WANDB_MODE=offline python main.py experiment=ViConEx_Hybrid/DDR seed=3141 name=DDR_ViConEx_Hybrid_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Full_DDR_GMP_Seed_3141/ViConEx_Full_SkinLesionDataModule_ViConEx_Full_DDR_GMP_Seed_3141__2025-08-03_10-14-45
CUDA_VISIBLE_DEVICES=0 WANDB_MODE=offline python main.py experiment=ViConEx_Hybrid/DDR seed=2718 name=DDR_ViConEx_Hybrid_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Full_DDR_GMP_Seed_2718/ViConEx_Full_SkinLesionDataModule_ViConEx_Full_DDR_GMP_Seed_2718__2025-08-03_10-16-08
CUDA_VISIBLE_DEVICES=0 WANDB_MODE=offline python main.py experiment=ViConEx_Hybrid/DDR seed=1618 name=DDR_ViConEx_Hybrid_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Full_DDR_GMP_Seed_1618/ViConEx_Full_SkinLesionDataModule_ViConEx_Full_DDR_GMP_Seed_1618__2025-08-03_10-17-27

# DDR - Cross-Fusion Visual-Text Tokens  [Done]
CUDA_VISIBLE_DEVICES=1 WANDB_MODE=offline python main.py experiment=ViConEx_Joint/DDR seed=3141 name=DDR_ViConEx_Joint_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Joint_DDR_GMP_Seed_3141/ViConEx_Joint_SkinLesionDataModule_ViConEx_Joint_DDR_GMP_Seed_3141__2025-08-04_10-24-45
CUDA_VISIBLE_DEVICES=1 WANDB_MODE=offline python main.py experiment=ViConEx_Joint/DDR seed=2718 name=DDR_ViConEx_Joint_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Joint_DDR_GMP_Seed_2718/ViConEx_Joint_SkinLesionDataModule_ViConEx_Joint_DDR_GMP_Seed_2718__2025-08-04_10-33-15
CUDA_VISIBLE_DEVICES=1 WANDB_MODE=offline python main.py experiment=ViConEx_Joint/DDR seed=1618 name=DDR_ViConEx_Joint_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Joint_DDR_GMP_Seed_1618/ViConEx_Joint_SkinLesionDataModule_ViConEx_Joint_DDR_GMP_Seed_1618__2025-08-04_18-33-46

# DDR - Text-Guided Tokens [Done]
CUDA_VISIBLE_DEVICES=2 WANDB_MODE=offline python main.py experiment=ViConEx_Text_Guided_Concepts/DDR seed=3141 name=DDR_ViConEx_Text_Guided_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Multimodal_DDR_GMP/ViConEx_SkinLesionDataModule_ViConEx_Multimodal_DDR_GMP__2025-07-29_21-00-14
CUDA_VISIBLE_DEVICES=2 WANDB_MODE=offline python main.py experiment=ViConEx_Text_Guided_Concepts/DDR seed=2718 name=DDR_ViConEx_Text_Guided_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Multimodal_DDR_GMP_Seed_2718/ViConEx_SkinLesionDataModule_ViConEx_Multimodal_DDR_GMP_Seed_2718__2025-08-01_15-03-22
CUDA_VISIBLE_DEVICES=2 WANDB_MODE=offline python main.py experiment=ViConEx_Text_Guided_Concepts/DDR seed=1618 name=DDR_ViConEx_Text_Guided_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Multimodal_DDR_GMP_Seed_1618/ViConEx_SkinLesionDataModule_ViConEx_Multimodal_DDR_GMP_Seed_1618__2025-08-01_21-13-29

####################################
# SynSkin
####################################

# SynSkin - Baseline [Done]
CUDA_VISIBLE_DEVICES=0 WANDB_MODE=offline python main.py experiment=ViConEx_Baseline/SynSkin_CaiT seed=3141 name=SynSkin_ViConEx_Baseline_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/SynSkin_CaiT_GMP_LSeparation-True_LConceptClass-True_LConceptPatch-True/VisXplain_SkinLesionDataModule_SynSkin_CaiT_GMP_LSeparation-True_LConceptClass-True_LConceptPatch-True__2025-06-11_09-51-25
CUDA_VISIBLE_DEVICES=1 WANDB_MODE=offline python main.py experiment=ViConEx_Baseline/SynSkin seed=2718 name=SynSkin_ViConEx_Baseline_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/SynSkin_ViConEx_Baseline_GMP_Seed_1618/VisXplain_SkinLesionDataModule_SynSkin_ViConEx_Baseline_GMP_Seed_1618__2025-08-01_22-01-06
CUDA_VISIBLE_DEVICES=1 WANDB_MODE=offline python main.py experiment=ViConEx_Baseline/SynSkin seed=1618 name=SynSkin_ViConEx_Baseline_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/SynSkin_ViConEx_Baseline_GMP_Seed_2718/VisXplain_SkinLesionDataModule_SynSkin_ViConEx_Baseline_GMP_Seed_2718__2025-08-01_21-58-11

# SynSkin - Cross-Fusion Visual-Text [Done]
CUDA_VISIBLE_DEVICES=1 WANDB_MODE=offline python main.py experiment=ViConEx_Joint/SynSkin seed=3141 name=SynSkin_ViConEx_Joint_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Joint_SynSkin_GMP_Seed_3141/ViConEx_Joint_SkinLesionDataModule_ViConEx_Joint_SynSkin_GMP_Seed_3141__2025-08-04_10-25-18
CUDA_VISIBLE_DEVICES=1 WANDB_MODE=offline python main.py experiment=ViConEx_Joint/SynSkin seed=2718 name=SynSkin_ViConEx_Joint_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Joint_SynSkin_GMP_Seed_2718/ViConEx_Joint_SkinLesionDataModule_ViConEx_Joint_SynSkin_GMP_Seed_2718__2025-08-04_10-33-58
CUDA_VISIBLE_DEVICES=1 WANDB_MODE=offline python main.py experiment=ViConEx_Joint/SynSkin seed=1618 name=SynSkin_ViConEx_Joint_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Joint_SynSkin_GMP_Seed_1618/ViConEx_Joint_SkinLesionDataModule_ViConEx_Joint_SynSkin_GMP_Seed_1618__2025-08-04_18-34-00

# SynSkin - Text-Guided Concepts [Done]
CUDA_VISIBLE_DEVICES=0 WANDB_MODE=offline python main.py experiment=ViConEx_Text_Guided_Concepts/SynSkin seed=3141 name=SynSkin_ViConEx_Text_Guided_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Multimodal_SYNSKIN_GMP/ViConEx_SkinLesionDataModule_ViConEx_Multimodal_SYNSKIN_GMP__2025-07-29_20-58-32
CUDA_VISIBLE_DEVICES=0 WANDB_MODE=offline python main.py experiment=ViConEx_Text_Guided_Concepts/SynSkin seed=2718 name=SynSkin_ViConEx_Text_Guided_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Multimodal_SYNSKIN_GMP_Seed_2718/ViConEx_SkinLesionDataModule_ViConEx_Multimodal_SYNSKIN_GMP_Seed_2718__2025-08-01_15-01-36
CUDA_VISIBLE_DEVICES=0 WANDB_MODE=offline python main.py experiment=ViConEx_Text_Guided_Concepts/SynSkin seed=1618 name=SynSkin_ViConEx_Text_Guided_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Multimodal_SYNSKIN_GMP_Seed_1618/ViConEx_SkinLesionDataModule_ViConEx_Multimodal_SYNSKIN_GMP_Seed_1618__2025-08-01_21-13-19

# SynSkin - ViConEx Hybrid (Default) [Done]
CUDA_VISIBLE_DEVICES=0 WANDB_MODE=offline python main.py experiment=ViConEx_Hybrid/SynSkin seed=3141 name=SynSkin_ViConEx_Hybrid_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Hybrid_SynSkin_GMP_Seed_3141/ViConEx_Hybrid_SkinLesionDataModule_ViConEx_Hybrid_SynSkin_GMP_Seed_3141__2025-08-05_11-04-51
CUDA_VISIBLE_DEVICES=0 WANDB_MODE=offline python main.py experiment=ViConEx_Hybrid/SynSkin seed=2718 name=SynSkin_ViConEx_Hybrid_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Hybrid_SynSkin_GMP_Seed_2718/ViConEx_Hybrid_SkinLesionDataModule_ViConEx_Hybrid_SynSkin_GMP_Seed_2718__2025-08-05_11-09-37
CUDA_VISIBLE_DEVICES=0 WANDB_MODE=offline python main.py experiment=ViConEx_Hybrid/SynSkin seed=1618 name=SynSkin_ViConEx_Hybrid_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Hybrid_SynSkin_GMP_Seed_1618/ViConEx_Hybrid_SkinLesionDataModule_ViConEx_Hybrid_SynSkin_GMP_Seed_1618__2025-08-05_19-44-32

# SynSkin - ViConEx Hybrid (Optimal Hyperparameters) [Done]
CUDA_VISIBLE_DEVICES=1 WANDB_MODE=offline python main.py experiment=ViConEx_Hybrid/SynSkin seed=3141 name=SynSkin_ViConEx_Hybrid_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Hybrid_SynSkin_Optimal_Hyper/ViConEx_Hybrid_SkinLesionDataModule_ViConEx_Hybrid_SynSkin_Optimal_Hyper_seed-3141_2025-08-26_12-18-54
CUDA_VISIBLE_DEVICES=1 WANDB_MODE=offline python main.py experiment=ViConEx_Hybrid/SynSkin seed=2718 name=SynSkin_ViConEx_Hybrid_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Hybrid_SynSkin_Optimal_Hyper/ViConEx_Hybrid_SkinLesionDataModule_ViConEx_Hybrid_SynSkin_Optimal_Hyper_seed-2718_2025-08-26_12-19-28
CUDA_VISIBLE_DEVICES=1 WANDB_MODE=offline python main.py experiment=ViConEx_Hybrid/SynSkin seed=1618 name=SynSkin_ViConEx_Hybrid_XAI_Metrics onlyEval=True load_checkpoint=/home/cristiano/phd/visxplain/logs/logs/runs/ViConEx_Hybrid_SynSkin_Optimal_Hyper/ViConEx_Hybrid_SkinLesionDataModule_ViConEx_Hybrid_SynSkin_Optimal_Hyper_seed-1618_2025-08-26_12-19-35