#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Aug  3 10:13:48 2023

@author: homai
"""

import os
import sys
import pandas as pd
from PIL import Image, ImageFile, ImageOps

import torch
import torch.nn as nn
from torch.utils.data import Dataset
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

class CustomDataset(Dataset):
    def __init__(self, img_siz, file: str, transform = None):
        self.img_siz   = img_siz
        self.file      = file
        self.transform = transform
        
    def __len__(self):
        return len(self.file)

    def __getitem__(self, idx):
        label = self.file.loc[idx, 'label']
        img_path = os.path.join(self.file.loc[idx, 'img_dir'], self.file.loc[idx, 'fileName'])   
    
        img = Image.open(img_path).convert('RGB') # .convert('L')
        # if self.img_siz != 224:
        img = img.resize((self.img_siz, self.img_siz)) 
        
        if self.transform:
           img = self.transform(img) # fig2 =plt.figure(); plt.imshow(img.permute(1, 2, 0)); plt.title('transformed image: '+str(img.size()))
        return (img, label, self.file.loc[idx, 'fileName']) 


    
def fundus_dataset(img_sz, path, transf):
    datafile  = pd.read_csv(path) # 'test_annotations.csv'
    print(len(datafile))
    dataset   = CustomDataset(img_siz=img_sz, file= datafile, transform= transf)    
    return dataset


