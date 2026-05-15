#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Oct 23 13:49:25 2025

@author: hrashi4
"""

import os
import sys
import cv2
import glob
import numpy as np
import pandas as pd


# =============== DA
path          = '/Volumes/Rashidisabet/Homa/Glaucoma_prediction/4.DA_project/prediction/results/'
fname         = '.csv'

test_df       = pd.read_csv(os.path.join(path, fname))
correct_preds = test_df[test_df['trgt_pred']==test_df['trgt_label']]







