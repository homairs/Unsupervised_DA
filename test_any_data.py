#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jul  8 17:15:33 2024

@author: homai
"""


import os
import csv
import random
import argparse
import numpy as np
import pandas as pd

import torch.nn as nn
import torch.nn.functional as F

from pytz import timezone
from datetime import datetime
import torch.backends.cudnn as cudnn
import torch.utils.data
from torchvision import transforms
from data_loader import GetLoader
from torchvision import datasets
from fundusloader import fundus_dataset
from normalize_fundus import get_mean_sd_to_normalize_fundus


def test(dataset_name, image_size, model_dir, saving_path_fname):
    assert dataset_name in ['MNIST', 'mnist_m', 'IODA_TVST', 'LAG', 'REFUGE', 'ORIGA', 'RIMEONE-DL', 'IODA_TVST_CROP', 'clinicianslabels_IODA_TVST']

    cuda = True
    cudnn.benchmark = True
    alpha = 0
    
    if cuda:
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        np.random.seed(0)
        random.seed(0)
        os.environ['PYTHONHASHSEED'] = str(0)


    """ test """
    print(model_dir)
    my_net = torch.load(model_dir)
    my_net = my_net.eval()

    if cuda:
        my_net = my_net.cuda()

    len_dataloader = len(dataloader)
    data_target_iter = iter(dataloader)

    i         = 0
    n_total   = 0
    n_correct = 0
    out_res   = []

    while i < len_dataloader:

        # test model using target data
        # data_target = data_target_iter.next()
        try:
            data_target = data_target_iter.__next__()
        except AttributeError:
            data_target = next(data_target_iter)

        
        
        t_img, t_label, img_fname = data_target
        batch_size = len(t_label)
        

        if cuda:
            t_img = t_img.cuda()
            t_label = t_label.cuda()

        class_output, _ = my_net(input_data=t_img, alpha=alpha)
        
        # ======= getting probabilities for revision
        prob = F.softmax(class_output, dim=1)
        c0_prob = prob[:,0]#.cpu().numpy()
        c1_prob = prob[:,1]#.cpu().numpy()
        
        # print(f'{i+1}/{len_dataloader}: t_img.size() = {tuple(t_img.size())}')
        
        pred = class_output.data.max(1, keepdim=True)[1]
        n_correct += pred.eq(t_label.data.view_as(pred)).cpu().sum()
        n_total += batch_size

        # ======= getting probabilities for revision
        out_res.append([t_label.detach().cpu(), pred.detach().cpu(), img_fname, c0_prob.detach().cpu(), c1_prob.detach().cpu()])

        i += 1

    accu = n_correct.data.numpy() * 1.0 / n_total
    
    with open(saving_path_fname, mode='w', newline='') as file:
        writer = csv.writer(file)

        writer.writerow(['fileName', 'trgt_label', 'trgt_pred', 'class0_prob', 'class1_prob']) 
        # Iterate over each tuple in the list
        for t_label, pred, fname, c0_prob, c1_prob in out_res:
            # Ensure both lists are of the same length
            length = min(len(t_label), len(pred))

            # Write each pair of elements to the CSV file
            for i in range(length):
                writer.writerow([fname[i], t_label[i].item(), pred[i].item(), c0_prob[i].item(), c1_prob[i].item()])
    return accu


def getOutFileName():
    now_CDT = datetime.now(timezone('America/Chicago'))
    current_time = now_CDT.strftime("%y-%m-%d_%H-%M-%S")
    return current_time



model_name = input("Insert the full model's name without '_best.pth':")
model_name = model_name+'_best.pth'

parser = argparse.ArgumentParser(description='Model Evaluation')
parser.add_argument("--dataset_name",     type=str,   default='MNIST')  # Target dataset's name
parser.add_argument('--img_sz', default=224,      type=int,   help='input image size')

args = parser.parse_args()


phase = 'test'
# ================ Load data
mu, sd               = get_mean_sd_to_normalize_fundus(f'../dataset/{args.dataset_name}.csv', args.img_sz) 
img_transform_source = transforms.Compose([
                       transforms.ToTensor(),
                       transforms.Normalize(mu, sd)
                       ])
dataset    = fundus_dataset(args.img_sz, f'../dataset/{args.dataset_name}_{phase}.csv', img_transform_source)
dataloader = torch.utils.data.DataLoader(dataset=dataset, batch_size=16, shuffle=False, num_workers=4)

print(f'Dataloader length= {len(dataloader.dataset)}!')
# ================    

model_path = os.path.join('../main_dir/prediction/models/', model_name)
res_path   = os.path.join('../main_dir/prediction/results/', model_name.replace('best.pth', f'{args.dataset_name}.csv'))
test_acc   = test(args.dataset_name, args.img_sz, model_path, res_path)

print('Model: %s \n, Accuracy on the %s dataset: %f\n' % (model_name, args.dataset_name, test_acc))


