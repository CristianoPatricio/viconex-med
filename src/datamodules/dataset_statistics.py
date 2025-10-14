import pandas as pd

# PH2
df_PH2_dataset = pd.read_csv("/home/cristiano/Documents/datasets/Dermatology/PH2/annotation_PH2_colors.csv")
print("\n############ PH2 ############")
print(df_PH2_dataset.sum(numeric_only=True))

# Derm7pt
df_Derm7pt_dataset = pd.read_csv("/home/cristiano/Desktop/visxplain/data/Derm7pt/annotations_Derm7pt_colors.csv")
print("\n############ Derm7pt ############")
print(df_Derm7pt_dataset.sum(numeric_only=True))

# SynSkin
df_SynSkin_dataset = pd.read_csv("/home/cristiano/Documents/datasets/Dermatology/SynSkin_v2/utils/annotations_synskin_v2_colors.csv")
print("\n############ SynSkin ############")
print(df_SynSkin_dataset.sum(numeric_only=True))

# HAM10000
df_HAM10000_dataset = pd.read_csv("/home/cristiano/Desktop/visxplain/data/HAM10000/annotations_HAM10000_colors.csv")
print("\n############ HAM10000 ############")
print(df_HAM10000_dataset.sum(numeric_only=True))

# ISIC 2018
df_ISIC2018_dataset = pd.read_csv("/home/cristiano/Documents/datasets/Dermatology/ISIC_2018/annotation_ISIC_2018_attributes.csv")
print("\n############ ISIC 2018 ############")
print(df_ISIC2018_dataset.sum(numeric_only=True))

# DDR
df_DDR_dataset = pd.read_csv("/home/cristiano/Desktop/Data_ViConEx/DDR/metadata/annotations_DDR_lesions_segmentation.csv")
print("\n############ DDR ############")
print(df_DDR_dataset.sum(numeric_only=True))