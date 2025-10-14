#!/bin/bash

GPU_ID="$1"

# Seed 1618
CUDA_VISIBLE_DEVICES=$GPU_ID WANDB_API_KEY=<INSERT_YOUR_API_KEY> python main.py experiment=ViConEx_Baseline/DDR_ViConEx seed=1618
CUDA_VISIBLE_DEVICES=$GPU_ID WANDB_API_KEY=<INSERT_YOUR_API_KEY> python main.py experiment=ViConEx_Baseline/ISIC2018_ViConEx seed=1618
CUDA_VISIBLE_DEVICES=$GPU_ID WANDB_API_KEY=<INSERT_YOUR_API_KEY> python main.py experiment=ViConEx_Baseline/HAM10000_ViConEx seed=1618
CUDA_VISIBLE_DEVICES=$GPU_ID WANDB_API_KEY=<INSERT_YOUR_API_KEY> python main.py experiment=ViConEx_Baseline/PH2_VisXplain seed=1618
CUDA_VISIBLE_DEVICES=$GPU_ID WANDB_API_KEY=<INSERT_YOUR_API_KEY> python main.py experiment=ViConEx_Baseline/Derm7pt_ViConEx seed=1618
CUDA_VISIBLE_DEVICES=$GPU_ID WANDB_API_KEY=<INSERT_YOUR_API_KEY> python main.py experiment=ViConEx_Baseline/SYNSKIN_Derm7pt seed=1618
CUDA_VISIBLE_DEVICES=$GPU_ID WANDB_API_KEY=<INSERT_YOUR_API_KEY> python main.py experiment=ViConEx_Baseline/SYNSKIN_HAM10000 seed=1618
CUDA_VISIBLE_DEVICES=$GPU_ID WANDB_API_KEY=<INSERT_YOUR_API_KEY> python main.py experiment=ViConEx_Baseline/SYNSKIN_PH2 seed=1618
CUDA_VISIBLE_DEVICES=$GPU_ID WANDB_API_KEY=<INSERT_YOUR_API_KEY> python main.py experiment=ViConEx_Baseline/SynSkin_CaiT seed=1618

# Seed 2718
CUDA_VISIBLE_DEVICES=$GPU_ID WANDB_API_KEY=<INSERT_YOUR_API_KEY> python main.py experiment=ViConEx_Baseline/DDR_ViConEx seed=2718
CUDA_VISIBLE_DEVICES=$GPU_ID WANDB_API_KEY=<INSERT_YOUR_API_KEY> python main.py experiment=ViConEx_Baseline/ISIC2018_ViConEx seed=2718
CUDA_VISIBLE_DEVICES=$GPU_ID WANDB_API_KEY=<INSERT_YOUR_API_KEY> python main.py experiment=ViConEx_Baseline/HAM10000_ViConEx seed=2718
CUDA_VISIBLE_DEVICES=$GPU_ID WANDB_API_KEY=<INSERT_YOUR_API_KEY> python main.py experiment=ViConEx_Baseline/PH2_VisXplain seed=2718
CUDA_VISIBLE_DEVICES=$GPU_ID WANDB_API_KEY=<INSERT_YOUR_API_KEY> python main.py experiment=ViConEx_Baseline/Derm7pt_ViConEx seed=2718
CUDA_VISIBLE_DEVICES=$GPU_ID WANDB_API_KEY=<INSERT_YOUR_API_KEY> python main.py experiment=ViConEx_Baseline/SYNSKIN_Derm7pt seed=2718
CUDA_VISIBLE_DEVICES=$GPU_ID WANDB_API_KEY=<INSERT_YOUR_API_KEY> python main.py experiment=ViConEx_Baseline/SYNSKIN_HAM10000 seed=2718
CUDA_VISIBLE_DEVICES=$GPU_ID WANDB_API_KEY=<INSERT_YOUR_API_KEY> python main.py experiment=ViConEx_Baseline/SYNSKIN_PH2 seed=2718
CUDA_VISIBLE_DEVICES=$GPU_ID WANDB_API_KEY=<INSERT_YOUR_API_KEY> python main.py experiment=ViConEx_Baseline/SynSkin_CaiT seed=2718

# Seed 3141
CUDA_VISIBLE_DEVICES=$GPU_ID WANDB_API_KEY=<INSERT_YOUR_API_KEY> python main.py experiment=ViConEx_Baseline/DDR_ViConEx seed=3141
CUDA_VISIBLE_DEVICES=$GPU_ID WANDB_API_KEY=<INSERT_YOUR_API_KEY> python main.py experiment=ViConEx_Baseline/ISIC2018_ViConEx seed=3141
CUDA_VISIBLE_DEVICES=$GPU_ID WANDB_API_KEY=<INSERT_YOUR_API_KEY> python main.py experiment=ViConEx_Baseline/HAM10000_ViConEx seed=3141
CUDA_VISIBLE_DEVICES=$GPU_ID WANDB_API_KEY=<INSERT_YOUR_API_KEY> python main.py experiment=ViConEx_Baseline/PH2_VisXplain seed=3141
CUDA_VISIBLE_DEVICES=$GPU_ID WANDB_API_KEY=<INSERT_YOUR_API_KEY> python main.py experiment=ViConEx_Baseline/Derm7pt_ViConEx seed=3141
CUDA_VISIBLE_DEVICES=$GPU_ID WANDB_API_KEY=<INSERT_YOUR_API_KEY> python main.py experiment=ViConEx_Baseline/SYNSKIN_Derm7pt seed=3141
CUDA_VISIBLE_DEVICES=$GPU_ID WANDB_API_KEY=<INSERT_YOUR_API_KEY> python main.py experiment=ViConEx_Baseline/SYNSKIN_HAM10000 seed=3141
CUDA_VISIBLE_DEVICES=$GPU_ID WANDB_API_KEY=<INSERT_YOUR_API_KEY> python main.py experiment=ViConEx_Baseline/SYNSKIN_PH2 seed=3141
CUDA_VISIBLE_DEVICES=$GPU_ID WANDB_API_KEY=<INSERT_YOUR_API_KEY> python main.py experiment=ViConEx_Baseline/SynSkin_CaiT seed=3141
