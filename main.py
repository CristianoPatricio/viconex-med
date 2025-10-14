import hydra
from omegaconf import DictConfig
import os
import dotenv 
import wandb 

from pytorch_lightning import (
    Callback,
    LightningDataModule,
    LightningModule,
    Trainer
)

import torch
from omegaconf import DictConfig, OmegaConf, open_dict
from typing import List, Optional
import pytorch_lightning as pl
from pytorch_lightning.plugins import DDPPlugin
import torch.nn.functional as F
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import TensorBoardLogger
from pytorch_lightning.loggers import LightningLoggerBase

from src.utils import utils

# load environment variables from `.env` file if it exists
# recursively searches for `.env` in all folders starting from work dir
dir_path = os.path.dirname(os.path.realpath(__file__))
dotenv.load_dotenv(dir_path + '/pc_environment.env', override=True)

log = utils.get_logger(__name__) # init logger

@hydra.main(config_path="configs/", config_name="default.yaml")
def main(cfg: DictConfig):
    """
    Main entry point for evaluation.

    :param cfg: DictConfig configuration composed by Hydra.
    """
    # torch.set_num_threads(8)

    # Pretty print config using Rich library
    if cfg.get("print_config"):
        utils.print_config(cfg, resolve=True, save_to_file=True)
    
    # base names for logging
    base = cfg.callbacks.model_checkpoint.monitor # naming of logs
    if 'early_stop' in cfg.callbacks:
        base_es = cfg.callbacks.early_stop.monitor # early stop base metric

    # load checkpoint if specified
    if cfg.get('load_checkpoint')  and (cfg.get('onlyEval') or cfg.get('resume_train')): # load stored checkpoint for testing or resuming training
        wandbID, checkpoints = utils.get_checkpoint(cfg, cfg.get('load_checkpoint')) # outputs a Dictionary of checkpoints and the corresponding wandb ID to resume the run 
        if cfg.get('new_wandb_run',False): # If we want to onlyEvaluate a run in a new wandb run
            cfg.logger.wandb.id = wandb.util.generate_id()
        else:
            if cfg.get('resume_wandb',True):
                log.info(f"Resuming wandb run")
                cfg.logger.wandb.resume = wandbID # this will allow resuming the wandb Run 

    cfg.logger.wandb.group = cfg.name  # specify group name in wandb 

     # Set plugins for lightning trainer
    if cfg.trainer.get('accelerator',None) == 'ddp': # for better performance in ddp mode
        plugs = DDPPlugin(find_unused_parameters=False)
    else: 
        plugs = None

    if "seed" in cfg: # for deterministic training (covers pytorch, numpy and python.random)
        log.info(f"Seed specified to {cfg.seed} by config")
        utils.seed_everything(cfg.seed)

    # Init lightning datamodule
    cfg.datamodule._target_ = f'src.datamodules.skin_lesion_datamodule.{cfg.datamodule.cfg.name}' # set datamodule target
    log.info(f"Instantiating datamodule <{cfg.datamodule._target_}>") 
    datamodule: LightningDataModule = hydra.utils.instantiate(cfg.datamodule) # instantiate datamodule

    # Init lightning model
    log.info(f"Instantiating model <{cfg.model._target_}>")
    model: LightningModule = hydra.utils.instantiate(cfg.model) # instantiate model

    # Init callbacks
    callbacks: List[Callback] = []
    if "callbacks" in cfg:
        for _, cb_conf in cfg.callbacks.items():
            if "_target_" in cb_conf:
                log.info(f"Instantiating callback <{cb_conf._target_}>")
                callbacks.append(hydra.utils.instantiate(cb_conf))

    # Init lightning loggers
    logger: List[LightningLoggerBase] = []
    if "logger" in cfg:
        for _, lg_conf in cfg.logger.items():
            if "_target_" in lg_conf:
                log.info(f"Instantiating logger <{lg_conf._target_}>")
                logger.append(hydra.utils.instantiate(lg_conf))

    # Load checkpoint if specified
    if cfg.get('load_checkpoint') and (cfg.get('onlyEval',False) or cfg.get('resume_train',False) ): # pass checkpoint to resume from
        with open_dict(cfg):
            cfg.trainer.resume_from_checkpoint = checkpoints['0']
            cfg.ckpt_path=None
        log.info(f"Restoring Trainer State of loaded checkpoint: {cfg.trainer.resume_from_checkpoint}")

    # Init trainer
    log.info(f"Instantiating trainer <{cfg.trainer._target_}>")
    trainer: Trainer = hydra.utils.instantiate(cfg.trainer, callbacks=callbacks, logger=logger, plugins=plugs)
    
    # Send some parameters from config to all lightning loggers
    log.info("Logging hyperparameters!")
    utils.log_hyperparameters(
        config=cfg,
        model=model,
        datamodule=datamodule,
        trainer=trainer,
        callbacks=callbacks,
        logger=logger,
    )

    if (not cfg.get('onlyEval',False) or cfg.get('resume_train',False)) : # train model
        log.info("Starting training!")
        trainer.fit(model=model, datamodule=datamodule)
    else: # load trained model
        model.load_state_dict(torch.load(checkpoints['0'])['state_dict'])

    # logging
    log.info(f"Best checkpoint path:\n{trainer.checkpoint_callback.best_model_path}")
    log.info(f"Best checkpoint metric:\n{trainer.checkpoint_callback.best_model_score}")
    trainer.logger.experiment[0].log({'best_ckpt_path':trainer.checkpoint_callback.best_model_path})
    trainer.logger.experiment[0].log({'logdir':trainer.log_dir})

    train_metrics = trainer.callback_metrics

    if cfg.get('onlyEval') or cfg.get("test_after_training"):
        log.info("Starting testing!")
        ckpt_path = cfg.get('ckpt_path', None)
        trainer.test(model=model, datamodule=datamodule, ckpt_path=ckpt_path)
        log.info(f"Best ckpt path: {ckpt_path}")

    # Make sure everything closed properly
    log.info("Finalizing!")
    utils.finish(
        config=cfg,
        model=model,
        datamodule=datamodule,
        trainer=trainer,
        callbacks=callbacks,
        logger=logger,
    )
    
if __name__ == "__main__":
    main()