import torch
import torch.nn as nn
import pytorch_lightning as pl

import torch.nn.functional as F
from torchmetrics.classification import BinaryAccuracy, MultilabelAUROC, MultilabelF1Score
from torchmetrics.segmentation import DiceScore

from src.models.modules.color_attention_model import ColorAttentionModel
from src.models.modules.panderm_model import PanDermModel
from src.models.encoder.panderm import panderm_base_patch16_224_finetune
from src.models.encoder.cait import cait_s24_224_concept

from src.utils.utils_eval import _visualize_attention, _generate_attention_maps_mct,_mean_dice_score, _mean_iou_score, _calculate_XAI_metrics

class VisXplain(pl.LightningModule):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg

        # TODO: make this dynamic
        if cfg.backbone.lower() == "cait":
            self.model = cait_s24_224_concept(cfg, pretrained=True, partial_weights=False, num_lesions=cfg.num_classes, num_classes=0)
        elif cfg.backbone.lower() == "pandermconcept":
            self.model = panderm_base_patch16_224_finetune(cfg, pretrained=True)
        elif cfg.backbone.lower().__contains__("panderm"):
            self.model = PanDermModel(cfg)
        else:
            self.model = ColorAttentionModel(cfg)
        
        self.lambda_color = cfg.lambda_color
        self.lambda_attn = cfg.lambda_attn
        self.pos_weight = torch.tensor(cfg.pos_weights, dtype=torch.float32)
        self.pooling = cfg.pooling
        
        self.criterion = nn.MultiLabelSoftMarginLoss()

    def forward(self, x, masks=None):
        if self.cfg.backbone.lower().__contains__("panderm"):
            return self.model(x, return_attn=True, attention_type=self.cfg.attention_type)
        else:
            return self.model(x, masks)

    def training_step(self, batch, batch_idx):
        x = batch["image"]
        y = batch["labels"]
        masks = batch["masks"]
        total_loss = 0

        if self.cfg.backbone.lower() == "cait":
            x = batch["image"]
            y = batch["labels"]
            masks = batch["masks"]

            concept_class_logits, concept_logits_mean, c_outputs, concept_patch_logits = self.model(x, pooling=self.pooling)

            # Concepts Mean Loss
            if self.cfg.concept_mean_loss:
                c_mean_loss = self.criterion(concept_logits_mean, y)
                total_loss = total_loss + c_mean_loss
            
            # Concept Class Tokens Loss
            if self.cfg.concept_cls_token_loss:
                c_cls_loss = self.criterion(concept_class_logits, y)
                total_loss = total_loss + c_cls_loss

            # Concept Patch Tokens Loss
            if self.cfg.concept_patch_token_loss:
                p_loss = F.multilabel_soft_margin_loss(concept_patch_logits, y)
                total_loss = total_loss + p_loss

            # Contrastive Class Tokens (CCT) regularization loss (adopted from MCTformer+)
            if self.cfg.contrastive_token_loss:
                c_outputs = c_outputs[-self.cfg.num_cct:]
                output_cls_embeddings = F.normalize(c_outputs, dim=-1)  # 2xBxCxD
                scores = output_cls_embeddings @ output_cls_embeddings.permute(0, 1, 3, 2)  # 2xBxCxC

                ground_truth = torch.arange(y.size(-1), dtype=torch.long, device=self.device)  # C
                ground_truth = ground_truth.unsqueeze(0).unsqueeze(0).expand(c_outputs.shape[0], c_outputs.shape[1],
                                                                             c_outputs.shape[2])  # 2xBxC
                regularizer_loss = torch.nn.CrossEntropyLoss(reduction='none')(scores.permute(1, 2, 3, 0),
                                                                               ground_truth.permute(1, 2, 0))  # BxCx2
                regularizer_loss = torch.mean(
                    torch.mean(torch.sum(regularizer_loss * y.unsqueeze(-1), dim=-2), dim=-1) / (
                                torch.sum(y, dim=-1) + 1e-8))
                
                total_loss = total_loss + self.cfg.contrastive_loss_weight * regularizer_loss            

            self.log("train_loss", total_loss, prog_bar=True, batch_size=x.size(0))

        elif self.cfg.backbone.lower() == "pandermconcept":
            breakpoint()
            outputs = self.model(x)
         
        elif self.cfg.backbone.lower().__contains__("panderm"):
            logits, attended_tokens, concept_patch_logits  = self.model(x)

            # Multilabel loss
            total_loss = self.criterion(logits, y)

            # Contrastive Class Tokens (CCT) regularization loss (adopted from MCTformer+)
            if self.cfg.contrastive_token_loss:
                output_cls_embeddings = F.normalize(attended_tokens, dim=-1)  # BxCxD
                scores = output_cls_embeddings @ output_cls_embeddings.transpose(1, 2)  # BxCxC

               # Ground truth labels: [C] → [B, C]
                ground_truth = torch.arange(attended_tokens.size(1), dtype=torch.long, device=self.device)  # [C]
                ground_truth = ground_truth.unsqueeze(0).expand(attended_tokens.size(0), -1)  # [B, C]

                # Cross-entropy loss: per-class for each sample
                # scores: [B, C, C], ground_truth: [B, C]
                regularizer_loss = torch.nn.CrossEntropyLoss(reduction='none')(scores, ground_truth)  # [B, C]

                # `targets` must be [B, C] with 0/1 indicating active classes
                regularizer_loss = torch.sum(regularizer_loss * y, dim=-1) / (torch.sum(y, dim=-1) + 1e-8)  # [B]
                regularizer_loss = regularizer_loss.mean()  # scalar
                
                total_loss = total_loss + self.cfg.contrastive_loss_weight * regularizer_loss


            self.log("train_loss", total_loss, prog_bar=True, batch_size=x.size(0))

        else:
            logits, attn_maps = self(x, masks.squeeze())
            #logits, attn_maps = self(x, None)

            # Color prediction loss
            loss_color = self.criterion(logits, y)

            # Attention loss
            loss_attn = self.model.masked_attention_loss(attn_maps, masks.squeeze(), y, num_patches=self.cfg.patch_size)

            # Total loss
            total_loss = self.lambda_color * loss_color + self.lambda_attn * loss_attn

            self.log("train_loss", total_loss, prog_bar=True, batch_size=x.size(0))
            self.log("loss_color", loss_color, prog_bar=True, batch_size=x.size(0))
            self.log("loss_attn", loss_attn, prog_bar=True, batch_size=x.size(0))

        return total_loss
    
    def validation_step(self, batch, batch_idx):
        x = batch["image"]
        y = batch["labels"]
        total_loss = 0
        
        if self.cfg.backbone.lower() == "cait":
            concept_class_logits, concept_logits_mean, c_outputs, concept_patch_logits = self.model(x, pooling=self.pooling)
            
            # Concepts Mean Loss
            if self.cfg.concept_mean_loss:
                c_mean_loss = self.criterion(concept_logits_mean, y)
                total_loss = total_loss + c_mean_loss

            # Concept Class Tokens Loss
            if self.cfg.concept_cls_token_loss:
                c_cls_loss = self.criterion(concept_class_logits, y)
                total_loss = total_loss + c_cls_loss

            # Concept Patch Tokens Loss
            if self.cfg.concept_patch_token_loss:
                p_loss = F.multilabel_soft_margin_loss(concept_patch_logits, y)
                total_loss = total_loss + p_loss
            
            # Contrastive Class Tokens (CCT) regularization loss (adopted from MCTformer+)
            if self.cfg.contrastive_token_loss:
                c_outputs = c_outputs[-self.cfg.num_cct:]
                output_cls_embeddings = F.normalize(c_outputs, dim=-1)  # 12xBxCxD
                scores = output_cls_embeddings @ output_cls_embeddings.permute(0, 1, 3, 2)  # 12xBxCxC

                ground_truth = torch.arange(y.size(-1), dtype=torch.long, device=self.device)  # C
                ground_truth = ground_truth.unsqueeze(0).unsqueeze(0).expand(c_outputs.shape[0], c_outputs.shape[1],
                                                                             c_outputs.shape[2])  # 12xBxC
                regularizer_loss = torch.nn.CrossEntropyLoss(reduction='none')(scores.permute(1, 2, 3, 0),
                                                                               ground_truth.permute(1, 2, 0))  # BxCx12
                regularizer_loss = torch.mean(
                    torch.mean(torch.sum(regularizer_loss * y.unsqueeze(-1), dim=-2), dim=-1) / (
                                torch.sum(y, dim=-1) + 1e-8))
                
                total_loss = total_loss + self.cfg.contrastive_loss_weight * regularizer_loss       
            
            # Concept logits are the average between concept class tokens and concept patch tokens
            logits = concept_logits_mean

            # Multilabel loss
            loss = total_loss

        elif self.cfg.backbone.lower().__contains__("panderm"):
            logits, _ = self(x)
            loss = self.criterion(logits, y)
        else:
            logits, attn_weights = self(x, None)
            loss = F.binary_cross_entropy_with_logits(logits, y)
            preds = torch.sigmoid(logits) > 0.5
            #acc = (preds == y.bool()).float().mean()
        
        # Compute metrics
        metric = BinaryAccuracy(multidim_average='samplewise')
        acc = metric(torch.sigmoid(logits), y)

        self.log("val_loss", loss, prog_bar=True, batch_size=x.size(0))
        self.log("val_acc", acc.mean(), prog_bar=True, batch_size=x.size(0))

        return {"val_loss": loss, "val_acc": acc.mean()}
    
    def test_step(self, batch, batch_idx):
        x = batch["image"]
        y = batch["labels"]
        masks = batch["masks"]
        pred_masks = None

        if self.cfg.backbone.lower() == "cait":
            class_logits, logits, concept_tokens, attn_weights, patch_attn, cross_attn_maps, = self.model(x, return_attn=True, n_layers=2, pooling=self.pooling)

            w_orig, h_orig = x.shape[2], x.shape[3]

            w, h = x.shape[2] - x.shape[2] % self.cfg.patch_size, x.shape[3] - x.shape[3] % self.cfg.patch_size
            w_featmap = w // self.cfg.patch_size
            h_featmap = h // self.cfg.patch_size

            loss = self.criterion(logits, y)
            preds = torch.sigmoid(logits) > 0.5
            
            patch_attn = torch.sum(patch_attn, dim=0) # B, 196, 196
            
            if self.cfg.patch_attn_refine:
                attn_weights = torch.matmul(patch_attn.unsqueeze(1), attn_weights.view(attn_weights.shape[0],attn_weights.shape[1], -1, 1)).reshape(attn_weights.shape[0],attn_weights.shape[1], w_featmap, h_featmap)  # B, num_concepts, 14, 14

            attn_weights = F.interpolate(attn_weights, size=(w_orig, h_orig), mode='bilinear', align_corners=False) # B, num_concepts, 224, 224
            pred_masks = attn_weights.clone()
            #attn_weights = attn_weights.cpu().numpy() * preds.int().clone().view(x.shape[0], self.cfg.num_classes, 1, 1).cpu().numpy() # B, num_concepts, 224, 224
            attn_weights = attn_weights.cpu().numpy()
        elif self.cfg.backbone.lower().__contains__("panderm"):
            logits, attn_weights = self(x)
            loss = self.criterion(logits, y)
            preds = torch.sigmoid(logits) > 0.5

            w_orig, h_orig = x.shape[2], x.shape[3]
            pred_masks = F.interpolate(attn_weights, size=(w_orig, h_orig), mode='bilinear', align_corners=False) 
        else:
            logits, attn_weights = self(x, None)
            loss = F.binary_cross_entropy_with_logits(logits, y)
            preds = torch.sigmoid(logits) > 0.5

            w_orig, h_orig = x.shape[2], x.shape[3]
            pred_masks = F.interpolate(attn_weights, size=(w_orig, h_orig), mode='bilinear', align_corners=False) 

        # Compute metrics
        metric = BinaryAccuracy(multidim_average='samplewise')
        acc = metric(torch.sigmoid(logits), y)

        auc_metric = MultilabelAUROC(num_labels=y.size(1), average="macro")
        auc = auc_metric(torch.sigmoid(logits), y.long())

        f1_metric = MultilabelF1Score(num_labels=y.size(1), average="micro").to('cuda')
        f1 = f1_metric(preds.int(), y.long())

        mean_dice_score = _mean_dice_score(preds=pred_masks, targets=masks)
        mean_iou = _mean_iou_score(preds=pred_masks, targets=masks, preds_cls=preds.int())

        # Calculate XAI metrics
        if self.cfg.calculate_xai_metrics:
            print("[INFO] Calculating XAI metrics... This may take some time. Grab a coffee ☕︎")
            mean_selectivity, mean_sparseness, mean_pointing_game, mean_continuity = _calculate_XAI_metrics(
                self, 
                attn_weights, 
                masks.cpu().numpy(), 
                preds.cpu().numpy(), 
                x.cpu().numpy(), 
                y.cpu().numpy(),
                model_name="ViConEx",
                pooling=self.pooling
            )
            
            # Log XAI metrics
            self.log("test_selectivity", mean_selectivity, batch_size=x.size(0))
            self.log("test_continuity", mean_continuity, batch_size=x.size(0))
            self.log("test_sparseness", mean_sparseness, batch_size=x.size(0))
            self.log("test_pointing_game", mean_pointing_game, batch_size=x.size(0))

        # Log metrics
        self.log("test_loss", loss, batch_size=x.size(0))
        self.log("test_acc", acc.mean(), batch_size=x.size(0))
        self.log("test_auc", auc, batch_size=x.size(0))
        self.log("test_f1", f1, batch_size=x.size(0))
        self.log("test_mean_dice_score", mean_dice_score, batch_size=x.size(0))
        self.log("test_mean_IoU", mean_iou, batch_size=x.size(0))

        # Visualize attention maps
        if self.cfg.visualize_attention_maps:
            if self.cfg.backbone.lower() in ["deit", "cait"]:
                _generate_attention_maps_mct(self, x, attn_weights, preds.cpu().numpy(), y.cpu().numpy(), batch["id"])
            else:
                _visualize_attention(self, x, attn_weights, preds.cpu().numpy(), y.cpu().numpy(), batch["id"])

        return {"test_loss": loss, "test_acc": acc.mean(), "test_auc": auc, "test_f1": f1, "test_mean_dice_score": mean_dice_score, "test_mean_IoU": mean_iou}

    def configure_optimizers(self):
        return torch.optim.AdamW(self.model.parameters(), lr=4e-5, weight_decay=1e-4)