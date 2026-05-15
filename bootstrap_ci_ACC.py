#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jul 29 15:21:18 2024

@author: homai
"""

import os
import sys
import torch
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.metrics import precision_recall_curve
from sklearn import metrics
from sklearn.metrics import auc
from sklearn.metrics import roc_auc_score

import scipy.stats as st
from scipy.stats import sem, t, iqr
import warnings; warnings.filterwarnings("ignore")


def get_acc_CI(path, iexp, method):
    res = pd.read_csv(os.path.join(path, iexp)) #load csv file here
    df = pd.DataFrame()
    
    if method == 'DA':
        df['pred']   = res['trgt_pred'] # prediction
        df['target'] = res['trgt_label']
    elif method == 'S-only':
        df['pred']   = res['pred'] # prediction
        df['target'] = res['label']
    
    score_temp = df.iloc[:, 0]
    score = score_temp.to_numpy()
    
    y_temp = df.iloc[:, 1]
    y = y_temp.to_numpy()
    
    calc_acc_CI(iexp, score, y)

    
def calc_acc_CI(iexp, score, y):
    acc_list = list()
    #bootstrap resamples for CI calc
    n_bootsraps = 1000
    for i in range(n_bootsraps):
        # idx = np.random.choice(np.arange(len(y)), int(len(y)/100), replace=False)
        idx = np.random.choice(np.arange(len(y)), int(len(y) - 10), replace=False)
        score_sample = score[idx]  # prediction
        y_sample = y[idx]          # target
        n_corrects = sum(1 for i in range(len(y_sample)) if score_sample[i]== y_sample[i])
        acc = (n_corrects/len(score_sample))
        
        acc_list.append(acc)
    
    ##========================= calculate stats
    alpha = 0.95
    p = ((1.0-alpha)/2.0) * 100
    lower = max(0.0, np.percentile(acc_list, p))
    p = (alpha+((1.0-alpha)/2.0)) * 100
    upper = min(1.0, np.percentile(acc_list, p))
    ci_ROC = (upper-lower)

    ##========================= print stats of interest
    print(f'Experiment: {iexp}')
    # print(f'Scipy {100-alpha*100}% CI for accuracy = [{low_b*100:.2f}, {up_b*100:.2f}]')
    print('%.1f confidence interval for accuracy= [%.1f%%, %.1f%%]' % (alpha*100, lower*100, upper*100))
    print('Confidence interval for accuracy  ', ci_ROC)
    print('Mean accuracy  ', np.mean(acc_list))
    print('-'*50)
    
    
# =====================================================
meth = 'DA' # 'DA' # 'S-only'
expr = 'tREFUGE_sIODA_TVST_CROP_24-09-20_15-36-28_REFUGE.csv'
dirc = '/Volumes/homa/Homa/Glaucoma_prediction/4.DA_project/prediction/results/'
get_acc_CI(dirc, expr, meth)




