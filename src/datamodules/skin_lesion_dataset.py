import torch
from torch.utils.data import Dataset
import pandas as pd
from PIL import Image
import os
import cv2
from albumentations.pytorch import ToTensorV2
import albumentations as A
import numpy as np

class PH2Dataset(Dataset):
    def __init__(self, csv_path, annotations_path, img_dir, mask_dir, dataset_name, transform=None):
        self.data = pd.read_csv(csv_path)
        self.csv_path = csv_path
        self.annotations = pd.read_csv(annotations_path)
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.dataset_name = dataset_name
        self.color_names = ["light_brown", "dark_brown", "black", "blue-gray", "red", "white"]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img_id = row["ID"]

        if self.dataset_name == "SYNSKIN_PH2":
            """Process data when dataset is SYNSKIN_PH2
            """
            
            # Load image
            if img_id.__contains__("SYNSKIN"):
                img_path = os.path.join(self.img_dir, "SynSkin", "data", img_id, f"{img_id}_synthetic.jpg")
            else:
                img_path = os.path.join(self.img_dir, "PH2", "images", f"{img_id}.jpg")
            image = cv2.imread(img_path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Load all 6 masks (one binary mask for each color)
            masks = []
            for color in self.color_names:
                if self.csv_path.__contains__("test"):
                    mask_path = os.path.join(self.mask_dir, "PH2", "masks", img_id, f"{img_id}_color_{color}.png")
                    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                    mask = (mask > 127).astype('uint8')  # Binarize
                else:
                    mask = np.zeros_like(image).astype('uint8')
                masks.append(mask)
        else:
            """Process data when dataset is PH2
            """

            # Load image
            img_path = f"{self.img_dir}/{img_id}.jpg"
            image = cv2.imread(img_path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Load all 6 masks (one binary mask for each color)
            masks = []
            for color in self.color_names:
                if self.csv_path.__contains__("test"):
                    mask_path = os.path.join(self.mask_dir, img_id, f"{img_id}_color_{color}.png")
                    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                    mask = (mask > 127).astype('uint8')  # Binarize
                else:
                    mask = np.zeros_like(image).astype('uint8')
                masks.append(mask)
        
        labels = torch.tensor(self.annotations.loc[self.annotations.ID == img_id].values[0][1:].astype(float))  # [0,1,0,1,...] (6 classes)
        
        # Prepare mask dict for Albumentations
        additional_masks = {f'mask{i}': masks[i] for i in range(6)} # TODO: Make this (5) flexible

        if self.transform:
            augmented = self.transform(image=image, **additional_masks)
            image = augmented['image']
            masks = torch.stack([augmented[f'mask{i}'] for i in range(6)], dim=0) # TODO: Make this (5) flexible
        else:
            image = ToTensorV2()(image=image)['image']
            masks = torch.stack([ToTensorV2()(image=mask)['image'][0] for mask in masks], dim=0)

        return {
            "image": image, 
            "masks": masks, 
            "labels": labels,
            "id": img_id
        }

class DDRDataset(Dataset):
    def __init__(self, csv_path, annotations_path, img_dir, mask_dir, dataset_name, transform=None):
        self.data = pd.read_csv(csv_path)
        self.csv_path = csv_path
        self.annotations = pd.read_csv(annotations_path)
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.dataset_name = dataset_name
        self.lesion_names = ["EX", "HE", "MA", "SE"]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img_id = row["ID"]

        # Load image
        img_path = f"{self.img_dir}/{img_id}.jpg"
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Load all 4 masks (one binary mask for each color)
        masks = []
        for lesion in self.lesion_names:
            if self.csv_path.__contains__("test"):
                mask_path = os.path.join(self.mask_dir, f"{img_id}_{lesion}.png")
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                mask = (mask > 127).astype('uint8')  # Binarize
            else:
                mask = np.zeros_like(image).astype('uint8')
            masks.append(mask)
        
        labels = torch.tensor(self.annotations.loc[self.annotations.ID == img_id].values[0][1:].astype(float))  # [0,1,0,1,...] (4 classes)
        
        # Prepare mask dict for Albumentations
        additional_masks = {f'mask{i}': masks[i] for i in range(4)} # TODO: Make this (4) flexible

        if self.transform:
            augmented = self.transform(image=image, **additional_masks)
            image = augmented['image']
            masks = torch.stack([augmented[f'mask{i}'] for i in range(4)], dim=0) # TODO: Make this (4) flexible
        else:
            image = ToTensorV2()(image=image)['image']
            masks = torch.stack([ToTensorV2()(image=mask)['image'][0] for mask in masks], dim=0)

        return {
            "image": image, 
            "masks": masks, 
            "labels": labels,
            "id": img_id
        }


class Derm7ptDataset(Dataset):
    def __init__(self, csv_path, annotations_path, img_dir, mask_dir, dataset_name, transform=None):
        self.data = pd.read_csv(csv_path)
        self.csv_path = csv_path
        self.annotations = pd.read_csv(annotations_path)
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.dataset_name = dataset_name
        self.color_names = ["light_brown", "dark_brown", "black", "blue_gray", "red", "white"]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img_id = row["images"]

        if self.dataset_name == "SYNSKIN_Derm7pt":
            """Process data when dataset is SYNSKIN_Derm7pt
            """
            # Load image
            if img_id.__contains__("SYNSKIN"):
                img_path = os.path.join(self.img_dir, "SynSkin", "data", img_id, f"{img_id}_synthetic.jpg")
            else:
                if os.path.exists(os.path.join(self.img_dir, "Derm7pt", "images", f"{img_id}.jpg")):   
                    img_path = os.path.join(self.img_dir, "Derm7pt", "images", f"{img_id}.jpg")
                else:
                    img_path = os.path.join(self.img_dir, "Derm7pt", "images", f"{img_id}.JPG")
            image = cv2.imread(img_path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Load all 6 masks (one binary mask for each color)
            masks = []
            for color in self.color_names:
                if self.csv_path.__contains__("test"):
                    mask_path = os.path.join(self.mask_dir, "Derm7pt", "masks", img_id, f"{img_id}_color_{color}.png")
                    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                    mask = (mask > 127).astype('uint8')  # Binarize
                else:
                    mask = np.zeros_like(image).astype('uint8')
                masks.append(mask)

        else:
            """Process data when dataset is Derm7pt
            """
            # Load image
            if os.path.exists(f"{self.img_dir}/{img_id}.jpg"):   
                img_path = f"{self.img_dir}/{img_id}.jpg"
            else:
                img_path = f"{self.img_dir}/{img_id}.JPG"
            image = cv2.imread(img_path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Load all 6 masks (one binary mask for each color)
            masks = []
            for color in self.color_names:
                if self.csv_path.__contains__("test"):
                    mask_path = os.path.join(self.mask_dir, img_id, f"{img_id}_color_{color}.png")
                    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                    mask = (mask > 127).astype('uint8')  # Binarize
                else:
                    mask = np.zeros_like(image).astype('uint8')
                masks.append(mask)
        
        labels = torch.tensor(self.annotations.loc[self.annotations.ID == img_id].values[0][1:].astype(float))  # [0,1,0,1,...] (6 classes)
        
        # Prepare mask dict for Albumentations
        additional_masks = {f'mask{i}': masks[i] for i in range(6)} # TODO: Make this (5) flexible

        if self.transform:
            augmented = self.transform(image=image, **additional_masks)
            image = augmented['image']
            masks = torch.stack([augmented[f'mask{i}'] for i in range(6)], dim=0) # TODO: Make this (5) flexible
        else:
            image = ToTensorV2()(image=image)['image']
            masks = torch.stack([ToTensorV2()(image=mask)['image'][0] for mask in masks], dim=0)

        return {
            "image": image, 
            "masks": masks, 
            "labels": labels,
            "id": img_id
        }


class ISIC2018Dataset(Dataset):
    def __init__(self, csv_path, annotations_path, img_dir, mask_dir, dataset_name, transform=None):
        self.data = pd.read_csv(csv_path)
        self.annotations = pd.read_csv(annotations_path)
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.dataset_name = dataset_name
        self.derm_attributes = ["globules", "milia_like_cyst", "negative_network", "pigment_network", "streaks"]
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img_id = row["ID"]

        # Load image
        img_path = f"{self.img_dir}/{img_id}"
        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Load all 5 masks (one binary mask for each derm attribute)
        masks = []
        for derm_attr in self.derm_attributes:
            mask_path = os.path.join(self.mask_dir, f"{img_id[:-4]}_attribute_{derm_attr}.png")
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            mask = (mask > 127).astype('uint8')  # Binarize
            masks.append(mask)
        
        # Get labels
        labels = torch.tensor(self.annotations.loc[self.annotations.ID == img_id[:-4]].values[0][1:].astype(float))  # [0,1,0,1,...] (5 classes)
        
        # Prepare mask dict for Albumentations
        additional_masks = {f'mask{i}': masks[i] for i in range(5)} # TODO: Make this (5) flexible

        if self.transform:
            augmented = self.transform(image=image, **additional_masks)
            image = augmented['image']
            masks = torch.stack([augmented[f'mask{i}'] for i in range(5)], dim=0) # TODO: Make this (5) flexible
        else:
            image = ToTensorV2()(image=image)['image']
            masks = torch.stack([ToTensorV2()(image=mask)['image'][0] for mask in masks], dim=0)

        return {
            "image": image, 
            "masks": masks, 
            "labels": labels,
            "id": img_id
        }

class HAM10000Dataset(Dataset):
    def __init__(self, csv_path, annotations_path, img_dir, mask_dir, dataset_name, transform=None):
        self.data = pd.read_csv(csv_path)
        self.csv_path = csv_path
        self.annotations = pd.read_csv(annotations_path)
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.dataset_name = dataset_name
        self.color_names = ["light_brown", "dark_brown", "black", "blue_gray", "red", "white"]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img_id = row["image_id"]

        if self.dataset_name == "SYNSKIN_HAM10000":
            """Process data when dataset is SYNSKIN_HAM10000
            """
            
            # Load image
            if img_id.__contains__("SYNSKIN"):
                img_path = os.path.join(self.img_dir, "SynSkin", "data", img_id, f"{img_id}_synthetic.jpg")
            else:
                img_path = os.path.join(self.img_dir, "HAM10000", "images", f"{img_id}.jpg")
            image = cv2.imread(img_path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Load all 6 masks (one binary mask for each color)
            masks = []
            for color in self.color_names:
                if self.csv_path.__contains__("test"):
                    mask_path = os.path.join(self.mask_dir, "HAM10000", "masks", img_id, f"{img_id}_color_{color}.png")
                    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                    mask = (mask > 127).astype('uint8')  # Binarize
                else:
                    mask = np.zeros_like(image).astype('uint8')
                masks.append(mask)
        else:
            """Process data when dataset is HAM10000
            """

            # Load image
            img_path = f"{self.img_dir}/{img_id}.jpg"
            image = cv2.imread(img_path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Load all 6 masks (one binary mask for each color)
            masks = []
            for color in self.color_names:
                if self.csv_path.__contains__("test"):
                    mask_path = os.path.join(self.mask_dir, img_id, f"{img_id}_color_{color}.png")
                    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                    mask = (mask > 127).astype('uint8')  # Binarize
                else:
                    mask = np.zeros_like(image).astype('uint8')
                masks.append(mask)
        
        labels = torch.tensor(self.annotations.loc[self.annotations.image_id == img_id].values[0][1:].astype(float))  # [0,1,0,1,...] (6 classes)
        
        # Prepare mask dict for Albumentations
        additional_masks = {f'mask{i}': masks[i] for i in range(6)} # TODO: Make this (5) flexible

        if self.transform:
            augmented = self.transform(image=image, **additional_masks)
            image = augmented['image']
            masks = torch.stack([augmented[f'mask{i}'] for i in range(6)], dim=0) # TODO: Make this (5) flexible
        else:
            image = ToTensorV2()(image=image)['image']
            masks = torch.stack([ToTensorV2()(image=mask)['image'][0] for mask in masks], dim=0)

        return {
            "image": image, 
            "masks": masks, 
            "labels": labels,
            "id": img_id
        }
        
class SkinLesionDataset(Dataset):
    def __init__(self, csv_path, annotations_path, img_dir, mask_dir, dataset_name, transform=None):
        self.data = pd.read_csv(csv_path)
        self.annotations = pd.read_csv(annotations_path)
        self.img_dir = img_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.dataset_name = dataset_name
        self.color_names = ["light_brown", "dark_brown", "black", "blue_gray", "red", "white"]

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        img_id = row["ID"]

        if self.dataset_name == "SynSkin":
            """SynSkin dataset"""
            img_path = os.path.join(self.img_dir, "SynSkin", "data", img_id, f"{img_id}_synthetic.jpg")
            image = cv2.imread(img_path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            # Load all 6 masks (one binary mask for each color)
            masks = []
            for color in self.color_names:
                mask_path = os.path.join(self.mask_dir, "SynSkin", "data", img_id, f"{img_id}_color_mask_{color}.png")
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                mask = (mask > 127).astype('uint8')  # Binarize
                masks.append(mask)
        elif self.dataset_name == "SynSkinPH2":
            """SynSkin + PH2 dataset"""
            if img_id.__contains__("IMD"):
                # PH2
                img_path = f"{self.img_dir}/PH2/jpg_images/{img_id}.jpg"
                image = cv2.imread(img_path)
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                
                # Load all 6 masks (one binary mask for each color)
                masks = []
                for color in self.color_names:
                    mask_path = os.path.join(self.img_dir, "PH2", "masks_colors", img_id, f"{img_id}_color_{color}.png")
                    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                    mask = (mask > 127).astype('uint8')  # Binarize
                    masks.append(mask)
            else:
                # ISIC
                img_path = f"{self.img_dir}/SynSkin_v2/data/{img_id[:12]}/{img_id}.jpg"
                image = cv2.imread(img_path)
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

                # Load all 6 masks (one binary mask for each color)
                masks = []
                for color in self.color_names:
                    mask_path = os.path.join(self.img_dir, "SynSkin_v2", "data", img_id[:12], f"{img_id[:12]}_color_mask_{color}.png")
                    mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                    mask = (mask > 127).astype('uint8')  # Binarize
                    masks.append(mask)
        elif self.dataset_name == "PH2":
            """PH2 dataset"""
            # PH2
            img_path = f"{self.img_dir}/{img_id}.jpg"
            image = cv2.imread(img_path)
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Load all 6 masks (one binary mask for each color)
            masks = []
            for color in self.color_names:
                mask_path = os.path.join(self.mask_dir, img_id, f"{img_id}_color_{color}.png")
                mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                mask = (mask > 127).astype('uint8')  # Binarize
                masks.append(mask)
        else:
            raise ValueError(f"The dataset {self.dataset_name} is not available.")

        if self.dataset_name != "PH2":
            labels = torch.tensor(self.annotations.loc[self.annotations.ID == img_id].values[0][1:].astype(float))  # [0,1,0,1,...] (6 classes)
        else:
            labels = torch.tensor(row[9:].values.astype(float))  # [0,1,0,1,...] (6 classes)

        # Prepare mask dict for Albumentations
        additional_masks = {f'mask{i}': masks[i] for i in range(6)} # TODO: Make this (5) flexible

        if self.transform:
            augmented = self.transform(image=image, **additional_masks)
            image = augmented['image']
            masks = torch.stack([augmented[f'mask{i}'] for i in range(6)], dim=0) # TODO: Make this (5) flexible
        else:
            image = ToTensorV2()(image=image)['image']
            masks = torch.stack([ToTensorV2()(image=mask)['image'][0] for mask in masks], dim=0)


        return {
            "image": image, 
            "masks": masks, 
            "labels": labels,
            "id": img_id
        }