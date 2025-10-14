import os
import hydra
import optuna
from omegaconf import DictConfig, OmegaConf
from optuna.integration import PyTorchLightningPruningCallback
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
import wandb
import dotenv 
from typing import List, Optional

from src.utils import utils

# load environment variables from `.env` file if it exists
# recursively searches for `.env` in all folders starting from work dir
dir_path = os.path.dirname(os.path.realpath(__file__))
dotenv.load_dotenv(dir_path + '/pc_environment.env', override=True)

log = utils.get_logger(__name__)

def objective(trial: optuna.Trial, cfg: DictConfig) -> float:
    """Optuna objective function to minimize validation loss."""
    
    # Define the hyperparameter search space for loss weights
    loss_weights = {
        # "mean_loss_weight": trial.suggest_float("mean_loss_weight", 0.1, 1.0),
        "cls_loss_weight": trial.suggest_float("cls_loss_weight", 0.1, 1.0),
        "patch_loss_weight": trial.suggest_float("patch_loss_weight", 0.1, 1.0),
        "text_loss_weight": trial.suggest_float("text_loss_weight", 0.1, 1.0),
        "contrastive_loss_weight": trial.suggest_float("contrastive_loss_weight", 0.1, 1.0),
    }

    OmegaConf.set_struct(cfg, False)
    
    # Update config with trial weights
    cfg.model.cfg.loss_weights = loss_weights

    OmegaConf.set_struct(cfg, True) 
    
    # Init lightning datamodule
    log.info(f"Instantiating datamodule <{cfg.datamodule._target_}>") 
    cfg.datamodule._target_ = f'src.datamodules.skin_lesion_datamodule.{cfg.datamodule.cfg.name}'
    datamodule = hydra.utils.instantiate(cfg.datamodule)
    
    # Init lightning model
    log.info(f"Instantiating model <{cfg.model._target_}>")
    model = hydra.utils.instantiate(cfg.model)
    
    # Setup callbacks
    checkpoint_callback = ModelCheckpoint(
        dirpath=f"checkpoints/trial_{trial.number}",
        monitor=cfg.callbacks.model_checkpoint.monitor,
        mode=cfg.callbacks.model_checkpoint.mode,
        save_top_k=1,
    )
    
    pruning_callback = PyTorchLightningPruningCallback(trial, monitor="val_loss")
    
    # Init trainer
    trainer = pl.Trainer(
        max_epochs=cfg.trainer.max_epochs,
        accelerator="gpu",
        devices=1,
        callbacks=[checkpoint_callback, pruning_callback],
        logger=True,
    )
    
    # Train the model
    trainer.fit(model=model, datamodule=datamodule)
    
    return trainer.callback_metrics["val_loss"].item()

@hydra.main(config_path="configs/", config_name="default.yaml")
def main(cfg: DictConfig):
    """Main entry point for hyperparameter optimization."""
    
    # Print config if specified
    if cfg.get("print_config"):
        utils.print_config(cfg, resolve=True, save_to_file=True)
    
    # Set seed for reproducibility
    if "seed" in cfg:
        utils.seed_everything(cfg.seed)
    
    # Create study
    study = optuna.create_study(
        direction="minimize",
        pruner=optuna.pruners.MedianPruner(),
        study_name=f"loss_weights_optimization_{cfg.name}",
        #storage=f"sqlite:///studies/{cfg.name}.db",
        #load_if_exists=True,
    )
    
    # Optimize
    study.optimize(
        lambda trial: objective(trial, cfg),
        n_trials=cfg.optuna.n_trials,
        timeout=cfg.optuna.timeout,
    )
    
    # Log results
    log.info("Best trial:")
    log.info(f"  Value: {study.best_trial.value}")
    log.info("  Params: ")
    for key, value in study.best_trial.params.items():
        log.info(f"    {key}: {value}")
    
    # Save best parameters
    best_params = OmegaConf.create(study.best_trial.params)
    OmegaConf.save(best_params, f"optuna/loss_weights/{cfg.name}_best.yaml")

if __name__ == "__main__":
    main()