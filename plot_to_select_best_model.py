 #!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Oct 12 11:25:20 2023

@author: homai
"""


import os
import re
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


def get_csv_files(path, start_string):
    files = os.listdir(path)
    files_list = [f for f in files if f.startswith(start_string) and f.endswith('.csv')]
    return files_list

def plot_res_all_exp(path, trgt_src_names, save_dir):
    files   = get_csv_files(path, trgt_src_names)
    fig, ax = plt.subplots(len(files),3, figsize=(12,(len(files)+5)*5))
    
    for idx, fname in enumerate(files):
        print(f'{idx}: {fname}')
        filepath = os.path.join(path, fname)
        df = pd.read_csv(filepath)
        df2 = df[df['domain_loss_t']<3]
        loss_plotter_one_exp(df2, fname, ax, idx)
    
    # fig.text(-0.02, 0.5, 'Domain loss', va='center', rotation='vertical', fontsize=15)
    # fig.text(0.25, 0.5, 'Classification loss', va='center', rotation='vertical', fontsize=15)
    # fig.text(0.65, 0.5, 'Classification accuracy', va='center', rotation='vertical', fontsize=15)
    
    # ax[int(len(files)/2),0].set_xlabel('Epoch', fontsize=9); ax[int(len(files)/2),0].set_ylabel('Domain loss', fontsize=9)
    # ax[int(len(files)/2),1].set_xlabel('Epoch', fontsize=9); ax[int(len(files)/2),1].set_ylabel('Classification loss', fontsize=9)
    # ax[int(len(files)/2),2].set_xlabel('Epoch', fontsize=9); ax[int(len(files)/2),2].set_ylabel('Classification accuracy', fontsize=9)
    
    orange_patch = mpatches.Patch(color='orange', label='Source')
    blue_patch   = mpatches.Patch(color='blue', label='Target')
    # fig.legend(handles=[orange_patch, blue_patch], loc='lower center', ncol=2, frameon=True, bbox_to_anchor=(0.5, 0.035))

    plt.tight_layout()
    plt.savefig(save_dir+f'res_{trgt_src_names}.png', dpi=300, bbox_inches='tight') #, pad_inches=0.01


def loss_plotter_one_exp(results, iexp, ax, i):
    tit  =  iexp
    
    bs  = np.unique(results['batch_size'])[0]
    lr  = np.unique(results['lr'])[0]
    img = np.unique(results['img_sz'])[0]
    net = np.unique(results['archit'])[0]

    ax[i,0].plot(np.arange(len(results)), results['domain_loss_s'], c='darkorange', linewidth=1) 
    ax[i,0].plot(np.arange(len(results)), results['domain_loss_t'], c='blue', linewidth=1)
    # ax[i,0].set_xlabel('Epoch', fontsize=11); ax[i,0].set_ylabel('Domain loss', fontsize=11)

    ax[i,1].plot(np.arange(len(results)), results['CL_loss_s'], c='darkorange', linewidth=1) 
    # ax[i,1].set_xlabel('Epoch', fontsize=11); ax[i,1].set_ylabel('Classification loss', fontsize=11)

    results = results.drop_duplicates(subset=['src_val_acc', 'trgt_val_acc'])
    
    ax[i,2].plot(np.arange(len(results))*50, results['src_val_acc'], c='darkorange', linewidth=1)
    ax[i,2].plot(np.arange(len(results))*50, results['trgt_val_acc'], c='blue', linewidth=1) 
    # ax[i,2].set_xlabel('Epoch', fontsize=11); ax[i,2].set_ylabel('Classification accuracy', fontsize=11)
    # ax[i,2].set_ylim([-0.05,1.05])
    ax[i,0].set_title(tit, fontsize=5); ax[i,1].set_title(tit, fontsize=5); ax[i,2].set_title(tit, fontsize=5) 
    ax[i,0].tick_params(axis='both', labelsize=7); ax[i,1].tick_params(axis='both', labelsize=7); ax[i,2].tick_params(axis='both', labelsize=7) 


# =============================================================== only get best model 
reading_path = '/Volumes/homa/Homa/Glaucoma_prediction/4.DA_project/prediction/results/'
saving_path  = reading_path
prefixes     = [
                # 'tRIMEONE-DL_sRIMEONE-DL', 
                # 'tRIMEONE-DL_sIODA_TVST_CROP', 
                # 'tIODA_TVST_CROP_sRIMEONE-DL',
                # 'tREFUGE_sREFUGE', 
                # 'tREFUGE_sIODA_TVST', 
                # 'tIODA_TVST_sREFUGE',
                # 'tLAG_sLAG', 
                # 'tLAG_sIODA_TVST', 
                # 'tIODA_TVST_sLAG',
                'tREFUGE_sLAG', 
                # 'tLAG_sREFUGE' 
                ]

# loss_plotter_one_exp(reading_path, 'tRIMEONE-DL_sIODA_TVST_CROP_24-04-20_11-10-50.csv', saving_path)

for iexp_prefix in prefixes:
    plot_res_all_exp(reading_path, iexp_prefix, saving_path)


