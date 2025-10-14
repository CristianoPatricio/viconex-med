import matplotlib.pyplot as plt
import cv2
import os
import wandb
import numpy as np

import torch.nn.functional as F
import torch
import torch.nn as nn

from timm.data.constants import IMAGENET_DEFAULT_MEAN, IMAGENET_DEFAULT_STD
from quantus.helpers.model.model_interface import ModelInterface
import quantus

class MCTformerModelWrapper(nn.Module, ModelInterface):
    """Wrapper class to make MCTformer model compatible with Quantus metrics."""
    
    def __init__(self, cfg, model, device):
        super(MCTformerModelWrapper, self).__init__()
        self.cfg = cfg
        self.model = model
        self.device = device

    def forward(self, x):
        """Forward pass implementation for nn.Module."""
        return self.predict(x)
        
    def predict(self, x: np.ndarray) -> np.ndarray:
        """Run model prediction."""
        with torch.no_grad():
            if isinstance(x, np.ndarray):
                x = torch.from_numpy(x).float()
            x = x.to(self.device)
            outputs = self.model(x, return_att=True, n_layers=2)
            logits, attn_weights, patch_attn = outputs
            
            return torch.sigmoid(logits).cpu().numpy()
        
    def get_explanations(self, x: np.ndarray) -> np.ndarray:
        """Run model prediction."""
        with torch.no_grad():
            if isinstance(x, np.ndarray):
                x = torch.from_numpy(x).float()
            x = x.to(self.device)
            outputs = self.model(x, return_att=True, n_layers=2)
            logits, attn_weights, patch_attn = outputs

            w_orig, h_orig = x.shape[2], x.shape[3]

            w, h = x.shape[2] - x.shape[2] % self.cfg.patch_size, x.shape[3] - x.shape[3] % self.cfg.patch_size
            w_featmap = w // self.cfg.patch_size
            h_featmap = h // self.cfg.patch_size

            patch_attn = torch.sum(patch_attn, dim=0) # B, 196, 196

            if self.cfg.patch_attn_refine:
                attn_weights = torch.matmul(patch_attn.unsqueeze(1), attn_weights.view(attn_weights.shape[0],attn_weights.shape[1], -1, 1)).reshape(attn_weights.shape[0],attn_weights.shape[1], w_featmap, h_featmap)  # B, num_concepts, 14, 14 

            attn_weights_resized = F.interpolate(attn_weights, size=(w_orig, h_orig), mode='bilinear', align_corners=False) # B, num_concepts, 224, 224
            explanation_map = attn_weights_resized.cpu().numpy()

            return explanation_map
    
    def shape_input(self, x: np.ndarray, shape: tuple, channel_first: bool = True, batched: bool = True) -> np.ndarray:
        """Reshape input array to model's expected format."""
        if len(x.shape) == 3:
            x = x[None, ...]
        if not channel_first:
            x = np.transpose(x, (0, 3, 1, 2))
        return x

    def get_model(self):
        """Return the underlying PyTorch model."""
        return self.model

    def state_dict(self):
        """Return model's state dict."""
        return self.model.state_dict()

    def get_random_layer_generator(self):
        """Return a generator for random layers."""
        return None

    def random_layer_generator_length(self):
        """Return length of random layer generator."""
        return 0

    def get_softmax_arg_model(self):
        """Return model that outputs softmax arguments."""
        return self.model

    def get_hidden_representations(self, x: np.ndarray) -> np.ndarray:
        """Return hidden layer representations."""
        return None

    def add_mean_shift_to_first_layer(self, mean_shift: np.ndarray):
        """Add mean shift to first layer."""
        pass

def mctformer_explain(model, inputs, targets, **kwargs) -> np.ndarray:
    """Compute the attributions and return an explanation in the same shape as x_batch (np.array).
    
    Args:
        inputs: numpy array of shape (B, C, H, W)

    Returns:
        explanation_map: numpy array of shape (B, num_concepts, H, W)
    """
    explanation_map = model.get_explanations(inputs)[:,targets.item(),:,:]
        
    return explanation_map # np.array of shape (1, 1, H, W)

class ViConExModelWrapper(nn.Module, ModelInterface):
    """Wrapper class to make ViConEx model compatible with Quantus metrics."""
    
    def __init__(self, cfg, model, pooling, device):
        super(ViConExModelWrapper, self).__init__()
        self.cfg = cfg
        self.model = model
        self.pooling = pooling
        self.device = device

    def forward(self, x):
        """Forward pass implementation for nn.Module."""
        return self.predict(x)
        
    def predict(self, x: np.ndarray) -> np.ndarray:
        """Run model prediction."""
        with torch.no_grad():
            if isinstance(x, np.ndarray):
                x = torch.from_numpy(x).float()
            x = x.to(self.device)
            (
                class_logits,
                output,
                concept_tokens,
                attn_weights,
                patch_attn,
                cross_attn_maps
            ) = self.model(x, return_attn=True, n_layers=1, pooling=self.pooling)
            
            return torch.sigmoid(output).cpu().numpy()
        
    def get_explanations(self, x: np.ndarray) -> np.ndarray:
        """Run model prediction."""
        with torch.no_grad():
            if isinstance(x, np.ndarray):
                x = torch.from_numpy(x).float()
            x = x.to(self.device)
            (
                class_logits,
                output,
                concept_tokens,
                attn_weights,
                patch_attn,
                cross_attn_maps
            ) = self.model(x, return_attn=True, n_layers=1, pooling=self.pooling)

            w_orig, h_orig = x.shape[2], x.shape[3]

            w, h = x.shape[2] - x.shape[2] % self.cfg.patch_size, x.shape[3] - x.shape[3] % self.cfg.patch_size
            w_featmap = w // self.cfg.patch_size
            h_featmap = h // self.cfg.patch_size

            patch_attn = torch.sum(patch_attn, dim=0) # B, 196, 196

            if self.cfg.patch_attn_refine:
                attn_weights = torch.matmul(patch_attn.unsqueeze(1), attn_weights.view(attn_weights.shape[0],attn_weights.shape[1], -1, 1)).reshape(attn_weights.shape[0],attn_weights.shape[1], w_featmap, h_featmap)  # B, num_concepts, 14, 14 

            attn_weights_resized = F.interpolate(attn_weights, size=(w_orig, h_orig), mode='bilinear', align_corners=False) # B, num_concepts, 224, 224
            explanation_map = attn_weights_resized.cpu().numpy()

            return explanation_map
    
    def shape_input(self, x: np.ndarray, shape: tuple, channel_first: bool = True, batched: bool = True) -> np.ndarray:
        """Reshape input array to model's expected format."""
        if len(x.shape) == 3:
            x = x[None, ...]
        if not channel_first:
            x = np.transpose(x, (0, 3, 1, 2))
        return x

    def get_model(self):
        """Return the underlying PyTorch model."""
        return self.model

    def state_dict(self):
        """Return model's state dict."""
        return self.model.state_dict()

    def get_random_layer_generator(self):
        """Return a generator for random layers."""
        return None

    def random_layer_generator_length(self):
        """Return length of random layer generator."""
        return 0

    def get_softmax_arg_model(self):
        """Return model that outputs softmax arguments."""
        return self.model

    def get_hidden_representations(self, x: np.ndarray) -> np.ndarray:
        """Return hidden layer representations."""
        return None

    def add_mean_shift_to_first_layer(self, mean_shift: np.ndarray):
        """Add mean shift to first layer."""
        pass

def viconex_explain(model, inputs, targets, **kwargs) -> np.ndarray:
    """Compute the attributions and return an explanation in the same shape as x_batch (np.array).
    
    Args:
        inputs: numpy array of shape (B, C, H, W)

    Returns:
        explanation_map: numpy array of shape (B, num_concepts, H, W)
    """
    explanation_map = model.get_explanations(inputs)[:,targets.item(),:,:]
    
    # Visualize Original Image along with the Attribution Map
    # import matplotlib.pyplot as plt

    # fig, axes = plt.subplots(1, 2, figsize=(8, 4))

    # # Original image
    # axes[0].imshow(np.transpose(inputs[0], (1,2,0)))
    # axes[0].set_title('Original Image')
    # axes[0].axis('off')
    
    # # Explanation Map
    # axes[1].imshow(np.transpose(explanation_map, (1,2,0)))
    # axes[1].set_title(f'Explanation Map')
    # axes[1].axis('off')

    # plt.tight_layout()
    # plt.savefig(f'explanation_map.png')
    # plt.close()
    
    # breakpoint()
    
    return explanation_map # np.array of shape (1, 1, H, W)

def _calculate_XAI_metrics(self, attn_weights, gt_masks, preds, x_batch, y_batch, model_name="ViConEx", pooling=None):
    """Calculate XAI metrics using Quantus.
    
    Args:
        attn_weights: numpy array of shape (B, num_concepts, H, W)
        gt_masks: numpy array of shape (B, num_concepts, H, W)
        preds: numpy array of shape (B, num_concepts)
        x_batch: numpy array of shape (B, C, H, W)
        y_batch: numpy array of shape (B, num_concepts)
    """

    # Wrap model for Quantus compatibility
    if model_name == "ViConEx":
        model_wrapper = ViConExModelWrapper(self.cfg, self.model, pooling, self.device)

        xai_methods = {
            "ViConEx_Explanation": viconex_explain,
        }

        # Define explanation function kwargs separately
        explain_func_kwargs = {
            "ViConEx_Explanation": {}  # Add any parameters needed by viconex_explain
        }
    elif model_name == "MCTformer":
        model_wrapper = MCTformerModelWrapper(self.cfg, self.model, self.device)
        
        xai_methods = {
            "MCTformer_Explanation": mctformer_explain,
        }

        explain_func_kwargs = {
            "MCTformer_Explanation": {}
        }
    else:
        raise ValueError(f"The specified model {model_name} has not a valid implementation.")
    
    metrics = {
        'Selectivity': quantus.Selectivity(patch_size=16, perturb_baseline="black"),        # The smaller the patch size, the longer it takes to calculate the metric
        'Continuity': quantus.Continuity(nr_steps=10, perturb_baseline="black"),
        'Sparseness': quantus.Sparseness(),
        'PointingGame': quantus.PointingGame()
    }
    
    xai_scores = {name: [] for name in metrics.keys()}
    
    evaluated_samples_count = 0
    total_samples_to_evaluate = 0
    for b in range(attn_weights.shape[0]):  # Batch dimension
        for c in range(attn_weights.shape[1]):  # Concept dimension
            if preds[b, c] == y_batch[b, c] == 1: 
                total_samples_to_evaluate += 1
                if not np.all((attn_weights[b, c] == 0)):  # Only evaluate for corrected predicted concepts with not blank attention maps
                    evaluated_samples_count += 1

                    attention = attn_weights[b, c]  # (H, W)
                    gt_mask = gt_masks[b, c]       # (H, W)
                    
                    # Skip if no ground truth mask
                    if not gt_mask.any():
                        continue
                    
                    # Reshape inputs to match Quantus requirements
                    x_input = x_batch[b:b+1]           # (1, C, H, W)
                    y_input = np.array([c])[None, ...]    # (1, 1)
                    a_input = attention[None, None, ...] # (1, 1, H, W)
                    s_input = gt_mask[None, None, ...] # (1, 1, H, W)

                    results = quantus.evaluate(
                        metrics=metrics,
                        xai_methods=xai_methods,
                        explain_func_kwargs=explain_func_kwargs,
                        agg_func=np.mean,
                        model=model_wrapper,
                        x_batch=x_input,
                        y_batch=y_input,
                        s_batch=s_input,
                    )

                    for name, _ in metrics.items():
                        xai_scores[name].append(results[list(xai_methods.keys())[0]][name].item())

    print(f"[INFO] - No. samples to evaluate/No. of actual evaluated concepts: {total_samples_to_evaluate}/{evaluated_samples_count}")

    # Calculate mean scores
    mean_scores = {
        name: np.mean(scores) if scores else 0.0 
        for name, scores in xai_scores.items()
    }
    
    return (
        mean_scores['Selectivity'],
        mean_scores['Sparseness'],
        mean_scores['PointingGame'],
        mean_scores['Continuity']
    )

def unnormalize(image_tensor):
    mean = torch.tensor(IMAGENET_DEFAULT_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_DEFAULT_STD).view(3, 1, 1)
    return image_tensor * std + mean

def _visualize_attention(self, image, attn_weights, preds, targets, img_id):

    ImagePathList = {'imagesGrid': os.path.join(os.getcwd(), 'attention_maps')}

    for key in ImagePathList :
        if not os.path.isdir(ImagePathList[key]):
            os.mkdir(ImagePathList[key])

    color_names = ["light_brown", "dark_brown", "black", "blue_gray", "red", "white"]

    for i, image_id in zip(range(image.shape[0]), img_id):
        if image_id in self.cfg.images_to_visualize:
            img = unnormalize(image[i].cpu()).permute(1, 2, 0).numpy()

            plt.figure(figsize=(12, 6))
            plt.subplot(2, 7, 1)
            plt.imshow(img)
            plt.title("Original Image")
            plt.axis("off")

            for j, cname in enumerate(color_names):
                attn_map = attn_weights[i, j].view(self.cfg.patch_size, self.cfg.patch_size).cpu().numpy()

                # Step 2: Normalize Heatmap for Visualization
                attn_map = (attn_map - np.min(attn_map)) / (np.max(attn_map) - np.min(attn_map))

                # Step 3: Resize Heatmap to Match Image Dimensions
                heatmap_resized = cv2.resize(attn_map, (img.shape[1], img.shape[0]))

                # Step 4: Convert Heatmap to Colormap
                heatmap_colored = cv2.applyColorMap(np.uint8(255 * heatmap_resized), cv2.COLORMAP_JET)
                heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
                rgb_image = (img * 255).clip(0, 255).astype(np.uint8)

                overlay_image = cv2.addWeighted(rgb_image, 0.6, heatmap_colored, 0.4, 0)

                plt.subplot(2, 7, j+2)
                plt.imshow(overlay_image)
                plt.title(f"Attention {cname}\n[Pred:{1 if preds[i][j] else 0} / GT: {int(targets[i][j])}]", fontsize=6)
                plt.axis("off")

            plt.tight_layout()

            if self.cfg.get('save_to_disc', True):
                plt.savefig(os.path.join(ImagePathList['imagesGrid'], '{}_{}_{}_attention_map.png'.format(self.cfg.backbone, self.cfg.name, image_id)),bbox_inches='tight')
            self.logger.experiment[0].log({'images/{}/{}/{}_attention_map.png'.format(self.cfg.backbone, self.cfg.name, image_id) : wandb.Image(plt)})
            
            plt.clf()
            plt.cla()
            plt.close() # save memory

def _generate_attention_maps_mct(self, image, attn_weights, preds, targets, img_id):

    ImagePathList = {'imagesGrid': os.path.join(os.getcwd(), 'attention_maps')}

    for key in ImagePathList :
        if not os.path.isdir(ImagePathList[key]):
            os.mkdir(ImagePathList[key])

    # color_names = ["light_brown", "dark_brown", "black", "blue_gray", "red", "white"]
    # TODO: Add list_concepts into model.cfg config for the other datasets
    list_of_concepts = self.cfg.list_concepts

    for i, image_id in zip(range(image.shape[0]), img_id):
        # image_id = image_id[:12] if len(image_id) > 12 else image_id
        if image_id in self.cfg.images_to_visualize:
            img = unnormalize(image[i].cpu()).permute(1, 2, 0).numpy()

            plt.figure(figsize=(12, 6))
            plt.subplot(2, 7, 1)
            plt.imshow(img)
            plt.title("Original Image")
            plt.axis("off")

            for j, cname in enumerate(list_of_concepts):
                attn_map = attn_weights[i, j]

                # Step 2: Normalize Heatmap for Visualization
                attn_map = (attn_map - np.min(attn_map)) / (np.max(attn_map) - np.min(attn_map) + 1e-8)

                #####################################
                # Colored overlay with uniform color
                # threshold = 0.5
                # binary_mask = (attn_map > threshold).astype(np.uint8)

                # rgb_image = (img * 255).clip(0, 255).astype(np.uint8)
                
                # # Create colored overlay with uniform color
                # overlay = np.zeros_like(rgb_image)
                # highlight_color = np.array([0, 255, 0], dtype=np.uint8)  # Orange color (RGB)
                # overlay[binary_mask == 1] = highlight_color

                # overlay_image = cv2.addWeighted(rgb_image, 0.7, overlay, 0.3, 0)
                ######################################
                
                # Step 4: Convert Heatmap to Colormap
                heatmap_colored = cv2.applyColorMap(np.uint8(255 * attn_map), cv2.COLORMAP_JET)
                heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
                rgb_image = (img * 255).clip(0, 255).astype(np.uint8)
                overlay_image = cv2.addWeighted(rgb_image, 0.6, heatmap_colored, 0.4, 0)
    
                plt.subplot(2, 7, j+2)
                plt.imshow(overlay_image)
                plt.title(f"Attention {cname}\n[Pred:{1 if preds[i][j] else 0} / GT: {int(targets[i][j])}]", fontsize=6)
                plt.axis("off")

            plt.tight_layout()

            if self.cfg.get('save_to_disc', True):
                plt.savefig(os.path.join(ImagePathList['imagesGrid'], '{}_{}_{}_attention_map.png'.format(self.cfg.backbone, self.cfg.name, image_id)),bbox_inches='tight')
            self.logger.experiment[0].log({'images/{}/{}/{}_attention_map.png'.format(self.cfg.backbone, self.cfg.name, image_id) : wandb.Image(plt)})
            
            plt.clf()
            plt.cla()
            plt.close() # save memory


def _mean_dice_score(preds, targets, epsilon=1e-6):
    """Computes the mean Dice score over batch and class dimensions.

    Args:
        preds (torch.Tensor): Predicted masks, shape (B, C, H, W), values in [0, 1] or binary.
        targets (torch.Tensor): Ground truth masks, shape (B, C, H, W), binary.
        epsilon (float, optional): Small value to avoid division by zero. Defaults to 1e-6.

    Returns:
        float: Mean Dice score over all classes and batch samples.
    """
    # Ensure predictions and targets are binary (if logits, need to apply threshold or sigmoid first)
    preds = (preds - torch.min(preds)) / (torch.max(preds) - torch.min(preds) + 1e-8) # min-max normalization
    preds = (preds > 0.5).float() # Binarize
    targets = targets.float()    

    # fig, axes = plt.subplots(2, 6, figsize=(18, 6))
    # axes = axes.flatten()

    # for i in range(6):
    #     ax = axes[i]
    #     ax.imshow(preds[0, i].cpu().numpy(), cmap='gray')
    #     ax.axis('off')
    
    # for i in range(6):
    #     ax = axes[i+6]
    #     ax.imshow(targets[0, i].cpu().numpy(), cmap='gray')
    #     ax.axis('off')
    
    # plt.tight_layout()
    # plt.savefig("debug_to_delete.png", bbox_inches='tight')

    # plt.clf()
    # plt.cla()
    # plt.close() # save memory

    # Flatten spatial dimensions
    dims = (2, 3) # H, W

    intersection = torch.sum(preds * targets, dim=dims)
    union = torch.sum(preds, dim=dims) + torch.sum(targets, dim=dims)

    dice = (2.0 * intersection + epsilon) / (union + epsilon)   # shape: (B, C)

    return dice.mean().item()   # scalar floats

def _mean_iou_score(preds, targets, preds_cls, epsilon=1e-6):
    """Computes the mean Intersection over Union (IoU) over batch and class dimensions.

    Args:
        preds (torch.Tensor): Predicted masks, shape (B, C, H, W), values in [0, 1] or binary.
        targets (torch.Tensor): Ground truth masks, shape (B, C, H, W), binary.
        preds_cls (torch.Tensor): Predicted class presence, shape (B, C), binary 0/1.
        epsilon (float, optional): Small value to avoid division by zero. Defaults to 1e-6.

    Returns:
        float: Mean IoU score over all classes and batch samples.
    """
    # Normalize and binarize predictions
    preds = (preds - torch.min(preds)) / (torch.max(preds) - torch.min(preds) + 1e-8)  # Min-max normalization
    preds = (preds > 0.5).float()  # Binarize
    targets = targets.float()

    # Flatten spatial dimensions
    dims = (2, 3)  # H, W

    intersection = torch.sum(preds * targets, dim=dims)
    union = torch.sum(preds + targets, dim=dims) - intersection

    iou = (intersection + epsilon) / (union + epsilon)  # shape: (B, C)

    return iou.mean().item()  # scalar float

def _get_roi_from_map(img, localization_map, threshold=0.5):
    """
    Extract the ROI from the image based on the localization map.
    
    Args:
        img: np.array of shape (H, W, 3)
        localization_map: np.array of shape (H, W) with values [0,1]
        threshold: activation threshold
    
    Returns:
        Cropped ROI image or original image if no region found
    """
    # Normalize color localization map
    localization_map = (localization_map - torch.min(localization_map)) / (torch.max(localization_map) - torch.min(localization_map) + 1e-8)  # Min-max normalization

    # Threshold localization map
    mask = (localization_map > threshold).astype(np.uint8)
    
    if mask.sum() == 0:
        return img  # Fallback: return original image

    # Find bounding box of activated region
    coords = cv2.findNonZero(mask)
    x, y, w, h = cv2.boundingRect(coords)

    # Crop original image
    roi = img[y:y+h, x:x+w]
    return roi
