#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Sep 27 12:30:34 2023

@author: homai
"""

import os
import pandas as pd
from PIL import Image

import torch
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from fundusloader import fundus_dataset


def get_mean_sd_to_normalize_fundus(data_file_path, img_siz):
    # Define a transform for Fundus data
    transform_fundus = transforms.Compose([
        transforms.ToTensor(),
    ])
    
    Fun_dataset = fundus_dataset(img_siz, data_file_path, transform_fundus)
    dataloader  = torch.utils.data.DataLoader(dataset=Fun_dataset, batch_size=4, num_workers=0)
    
    
    mean = torch.zeros(3)
    sd = torch.zeros(3)
    total_samples = 0
    
    for batch in dataloader:
        data, _, _ = batch
        batch_samples = data.size(0)
        data = data.view(batch_samples, data.size(1), -1)
        mean += data.mean(2).sum(0)
        sd += data.std(2).sum(0)
        total_samples += batch_samples
    
    mean /= total_samples
    sd /= total_samples
    
    print(f'Mean of fundus data= {mean}, and SD= {sd}')
    # Mean of fundus data= tensor([0.5631, 0.3653, 0.2102]), and SD= tensor([0.1670, 0.1395, 0.0856])
    return mean, sd