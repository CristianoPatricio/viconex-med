from pytorch_lightning import LightningDataModule
from torch.utils.data import DataLoader
from torchvision import transforms
from src.datamodules.skin_lesion_dataset import SkinLesionDataset, HAM10000Dataset, ISIC2018Dataset, Derm7ptDataset, DDRDataset, PH2Dataset
from src.datamodules.transforms import get_train_transform, get_val_transform

class SkinLesionDataModule(LightningDataModule):
    def __init__(self, cfg):
        super(SkinLesionDataModule, self).__init__()
        self.cfg = cfg
        self.train_csv = cfg.path.train_csv
        self.val_csv = cfg.path.val_csv
        self.test_csv = cfg.path.test_csv
        self.image_dir = cfg.path.image_dir
        self.mask_dir = cfg.path.mask_dir
        self.batch_size = cfg.batch_size
        self.num_workers = cfg.num_workers
        self.dataset_name = cfg.dataset_name
        self.annotations_csv = cfg.path.annotations_csv if cfg.path.annotations_csv is not None else None

    def setup(self, stage=None):
        if self.dataset_name in ["HAM10000", "SYNSKIN_HAM10000"]:
            self.train_dataset = HAM10000Dataset(self.train_csv, self.annotations_csv ,self.image_dir, self.mask_dir, self.dataset_name, transform=get_train_transform())
            self.val_dataset = HAM10000Dataset(self.val_csv, self.annotations_csv, self.image_dir, self.mask_dir, self.dataset_name, transform=get_val_transform())
            self.test_dataset = HAM10000Dataset(self.test_csv, self.annotations_csv, self.image_dir, self.mask_dir, self.dataset_name, transform=get_val_transform())
        elif self.dataset_name == "ISIC2018":
            self.train_dataset = ISIC2018Dataset(self.train_csv, self.annotations_csv ,self.image_dir, self.mask_dir, self.dataset_name, transform=get_train_transform())
            self.val_dataset = ISIC2018Dataset(self.val_csv, self.annotations_csv, self.image_dir, self.mask_dir, self.dataset_name, transform=get_val_transform())
            self.test_dataset = ISIC2018Dataset(self.test_csv, self.annotations_csv, self.image_dir, self.mask_dir, self.dataset_name, transform=get_val_transform())
        elif self.dataset_name in ["Derm7pt", "SYNSKIN_Derm7pt"]:
            self.train_dataset = Derm7ptDataset(self.train_csv, self.annotations_csv ,self.image_dir, self.mask_dir, self.dataset_name, transform=get_train_transform())
            self.val_dataset = Derm7ptDataset(self.val_csv, self.annotations_csv, self.image_dir, self.mask_dir, self.dataset_name, transform=get_val_transform())
            self.test_dataset = Derm7ptDataset(self.test_csv, self.annotations_csv, self.image_dir, self.mask_dir, self.dataset_name, transform=get_val_transform())
        elif self.dataset_name == "DDR":
            self.train_dataset = DDRDataset(self.train_csv, self.annotations_csv ,self.image_dir, self.mask_dir, self.dataset_name, transform=get_train_transform())
            self.val_dataset = DDRDataset(self.val_csv, self.annotations_csv, self.image_dir, self.mask_dir, self.dataset_name, transform=get_val_transform())
            self.test_dataset = DDRDataset(self.test_csv, self.annotations_csv, self.image_dir, self.mask_dir, self.dataset_name, transform=get_val_transform())
        elif self.dataset_name in ["PH2", "SYNSKIN_PH2"]:
            self.train_dataset = PH2Dataset(self.train_csv, self.annotations_csv ,self.image_dir, self.mask_dir, self.dataset_name, transform=get_train_transform())
            self.val_dataset = PH2Dataset(self.val_csv, self.annotations_csv, self.image_dir, self.mask_dir, self.dataset_name, transform=get_val_transform())
            self.test_dataset = PH2Dataset(self.test_csv, self.annotations_csv, self.image_dir, self.mask_dir, self.dataset_name, transform=get_val_transform())
        else:
            self.train_dataset = SkinLesionDataset(self.train_csv, self.annotations_csv, self.image_dir, self.mask_dir, self.dataset_name, transform=get_train_transform())
            self.val_dataset = SkinLesionDataset(self.val_csv, self.annotations_csv, self.image_dir, self.mask_dir, self.dataset_name, transform=get_val_transform())
            self.test_dataset = SkinLesionDataset(self.test_csv, self.annotations_csv, self.image_dir, self.mask_dir, self.dataset_name, transform=get_val_transform())

    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers, drop_last=True, pin_memory=True)

    def val_dataloader(self):
        return DataLoader(self.val_dataset, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers, drop_last=True, pin_memory=True)

    def test_dataloader(self):
        return DataLoader(self.test_dataset, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers, pin_memory=True)
