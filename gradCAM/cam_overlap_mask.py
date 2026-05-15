import os
import sys
import cv2
import glob
import numpy as np
import pandas as pd

import argparse
from PIL import Image
import matplotlib.pyplot as plt

import torch
from torchvision import models
from pytorch_grad_cam import GradCAM, \
    ScoreCAM, \
    GradCAMPlusPlus, \
    AblationCAM, \
    XGradCAM, \
    EigenCAM, \
    EigenGradCAM, \
    LayerCAM, \
    FullGrad
from pytorch_grad_cam import GuidedBackpropReLUModel
from pytorch_grad_cam.utils.image import show_cam_on_image, \
    deprocess_image, \
    preprocess_image, \
    preprocess_mask
import torchvision.transforms as transforms

import torchvision
from model import *
import warnings; warnings.filterwarnings("ignore")

from fundus_data import *

def my_resnet18(in_channels, out_features):
    model = torchvision.models.resnet18(pretrained=True)
    model.conv1 = nn.Conv2d(in_channels, 64, kernel_size=5, stride=1, padding=3, bias=False)
    model.fc = nn.Linear(model.fc.in_features, out_features)
    print('Read my resnet18 model for source-only method!')
    return model

def my_resnet50(in_channels, out_features):
    print('------ changing model slightly!')
    model = torchvision.models.resnet50(pretrained=True)
    model.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
    model.fc = nn.Linear(model.fc.in_features, out_features)
    print('Read my resnet50 model for source-only method!')
    return model


def calc_iou_dice(tensor1: torch.Tensor, tensor2: torch.Tensor) -> float:
    """
    Calculate Intersection over Union (IoU) between two binary tensors.
    """
    # Convert tensors to NumPy arrays
    array1 = tensor1.numpy()
    array2 = tensor2.numpy()
    
    # Compute intersection and union
    intersection = np.logical_and(array1, array2).sum()
    union = np.logical_or(array1, array2).sum()
    
    # Calculate IoU
    iou = intersection / union if union != 0 else 0
    
    dice_score = 2 * intersection / union if union != 0 else 0
    return iou, dice_score


def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--use-cuda', action='store_true', default=False,
                        help='Use NVIDIA GPU acceleration')

    parser.add_argument("--archit", dest="archit", type=str, default='resnet50', choices=['resnet18', 'resnet50'])
    parser.add_argument("--CL_method", dest="CL_method", type=str, default='DA', choices=['DA', 'SO'])
    parser.add_argument("--iou_thresh", dest="iou_thresh", type=float, nargs='+', default=[0.6])
    parser.add_argument('--dilation', default=False, action='store_true',help='Applies elliptical dilation to the ONH mask')

    parser.add_argument("--pSaving_model", dest="save_dir_modl", type=str, default='../../main_dir/prediction/models/') 
    parser.add_argument("--pSaving_res", dest="save_dir_res", type=str, default='../../main_dir/prediction/results/visualization_CAM/') 
    
    parser.add_argument('--aug_smooth', action='store_true',help='Apply test time augmentation to smooth the CAM')
    parser.add_argument('--eigen_smooth',action='store_true',help='Reduce noise by taking the first principle componenet'
        'of cam_weights*activations')
    
    parser.add_argument('--method', type=str, default='gradcam',
                        choices=['gradcam', 'gradcam++',
                                 'scorecam', 'xgradcam',
                                 'ablationcam', 'eigencam',
                                 'eigengradcam', 'layercam', 'fullgrad'],
                        help='Can be gradcam/gradcam++/scorecam/xgradcam'
                             '/ablationcam/eigencam/eigengradcam/layercam')
    
    parser.add_argument("--image_resize", dest="img_size", type=int, default=224)

    parser.add_argument("--separate_plot", dest="separate_plot", action='store_true')  
    parser.add_argument("--pred_mask", dest="pred_mask", action='store_true')     
    
    
    args = parser.parse_args()
    return args


def call_load_model(model, mdir, fName, opts):
    if opts.CL_method == 'DA':
        model_dir = os.path.join(mdir, fName+"_best.pth")
        model = torch.load(model_dir)
        print('A saved DA model is loaded!')
    elif opts.CL_method == 'SO':
        model_dir = os.path.join(mdir, fileName+".pth")
        model.load_state_dict(torch.load(model_dir))
        print('A saved S-only model is loaded!')
    return model


if __name__ == '__main__':
    """ python cam.py -annot_dir <path_to_image>
    Example usage of loading an image, and computing:
        1. CAM
        2. Guided Back Propagation
        3. Combining both
    """

    args = get_args()
    cuda_use = False
    if torch.cuda.is_available():
        cuda_use = True
        print('Using GPU!')
    else:
        cuda_use =False
        print('Using CPU!')
    
    methods = \
        {"gradcam": GradCAM,
         "scorecam": ScoreCAM,
         "gradcam++": GradCAMPlusPlus,
         "ablationcam": AblationCAM,
         "xgradcam": XGradCAM,
         "eigencam": EigenCAM,
         "eigengradcam": EigenGradCAM,
         "layercam": LayerCAM,
         "fullgrad": FullGrad}
    
    # ============= initialize the model
    if args.CL_method == 'DA' and args.archit == 'resnet50':
        model = ResNet50Model()
    elif args.CL_method == 'DA' and args.archit == 'resnet18':
        model = ResNet18Model() 
    elif args.CL_method=='SO' and args.archit == 'resnet50':
        model = my_resnet50(in_channels=3, out_features=2)
    elif args.CL_method=='SO' and args.archit == 'resnet18':
        model = my_resnet18(in_channels=3, out_features=2)           
        
    # ----------------------- get the name of the model you want to load
    src_data     = input("Enter Source data name: ")
    trgt_data    = input("Enter TARGET data name: ")
    test_on_data = input("Enter TEST-ON data name: ")
    fileName     = input("Enter the model name without '_best.pth': ")
    
    model = call_load_model(model, args.save_dir_modl, fileName, args)
    print(f'{args.archit} model loaded!')
    
    
    # Choose the target layer you want to compute the visualization for. Usually this will be the last convolutional layer in the model.
    # Some common choices can be: Resnet18 and 50: model.layer4[-1], VGG, densenet161: model.features[-1], mnasnet1_0: model.layers[-1]
    # You can print the model to help chose the layer. You can pass a list with several target layers, in that case the CAMs will be computed per layer and then aggregated.
    # You can also try selecting all layers of a certain type, with e.g:
    # from pytorch_grad_cam.utils.find_layers import find_layer_types_recursive
    # find_layer_types_recursive(model, [torch.nn.ReLU])
    
    if args.CL_method == 'DA':
        target_layers = [model.features[7][-1]]
    elif args.CL_method == 'SO':
        target_layers = [model.layer4[-1]]

    idx = -1
    data_file  = pd.read_csv(os.path.join('../../main_dir/dataset/', f'{test_on_data}_test.csv'))
    f_mu, f_sd = get_mean_sd_to_normalize_fundus(os.path.join('../../main_dir/dataset/', f'{test_on_data}_test.csv'), args.img_size) 
    
    
    if 'IODA_TVST' in src_data:
        src_data = src_data.replace('IODA_TVST', 'UIC')
    if 'IODA_TVST' in trgt_data:
        trgt_data = trgt_data.replace('IODA_TVST', 'UIC')
    if 'IODA_TVST' in test_on_data:
        test_on_data = test_on_data.replace('IODA_TVST', 'UIC')
    

    res_df = pd.DataFrame()
    res_df.loc[idx, 'model_name']   = fileName
    for idx in range(len(data_file)-1):
        idx = idx + 1
        img_name = data_file.loc[idx, 'fileName']
        label    = data_file.loc[idx, 'label']
        img_dir  = data_file.loc[idx, 'img_dir']
        img_dir = '../'+img_dir
        print(f'{img_name}, {label}, {img_dir}')
        # ------------------------------------------===========================================================
        print(os.path.join(img_dir, img_name))    
        img  = cv2.imread(os.path.join(img_dir, img_name), 1)[:, :, ::-1]
        img  = cv2.resize(img, (args.img_size,args.img_size))    
        img  = np.float32(img) / 255
        
        mask = cv2.imread(os.path.join(img_dir.replace('image', 'mask'), img_name), cv2.IMREAD_GRAYSCALE)  # Read as grayscale
        mask = cv2.resize(mask, (args.img_size,args.img_size))    
        mask = np.float32(mask) / 255
        
        
        #----------- dilate the mask
        if args.dilation:
            N = 50  # Number of pixels to dilate around the ONH border
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (N, N))  # Elliptical kernel
            mask = cv2.dilate(mask, kernel, iterations=1)

        # input_tensor = preprocess_image(img, mean=[0.5, 0.5, 0.5], std=[0.2, 0.2, 0.2])
        input_tensor = preprocess_image(img, mean=f_mu, std=f_sd)
        mask_tensor  = preprocess_mask(mask).squeeze()
        # ------------------------------------------===========================================================
        # If None, returns the map for the highest scoring category.
        # Otherwise, targets the requested category.
        target_category = [label] #[1 for _ in range(len(input_tensor))] # None #[25] 
        if idx % 500 ==0:
            print('Getting CAM for image ', idx, ': ', img_name, ', target_category=', target_category)
    
        # Using the with statement ensures the context is freed, and you can
        # recreate different CAM objects in a loop.
        cam_algorithm = methods[args.method]
        with cam_algorithm(model=model,
                           target_layers=target_layers,
                           use_cuda=True) as cam:
    
            # AblationCAM and ScoreCAM have batched implementations.
            # You can override the internal batch size for faster computation.
            cam.batch_size = 32
    
            grayscale_cam = cam(input_tensor=input_tensor,
                                target_category=target_category,
                                aug_smooth=args.aug_smooth,
                                eigen_smooth=args.eigen_smooth)
    
            # Here grayscale_cam has only one image in the batch
            grayscale_cam = grayscale_cam[0, :]

            cam_image = show_cam_on_image(img, grayscale_cam, use_rgb=True)
    
            # cam_image is RGB encoded whereas "cv2.imwrite" requires BGR encoding.
            cam_image = cv2.cvtColor(cam_image, cv2.COLOR_RGB2BGR)
    
        gb_model = GuidedBackpropReLUModel(model=model, use_cuda=True)
        gb = gb_model(input_tensor, target_category=target_category)
    
        cam_mask = cv2.merge([grayscale_cam, grayscale_cam, grayscale_cam])
        cam_gb = deprocess_image(cam_mask * gb)
        gb = deprocess_image(gb)
    
        # -------------------------------------- Save grad-cam images
        save_name = args.CL_method+'_s'+src_data+'-t'+trgt_data+'__'+test_on_data+f'_{args.dilation}/'
        saving_dir = args.save_dir_res+ save_name
        if not os.path.exists(saving_dir):
            os.makedirs(saving_dir)    
        
        fig, ax1 = plt.subplots(1, 2, sharex=True, sharey=True)
        ax1[0].imshow(img); ax1[0].set_title('Original', fontsize=10)
        ax1[0].text(10, 20, str(label), color='red', fontsize=11, fontweight='bold')
        ax1[1].imshow(cv2.cvtColor(cam_image, cv2.COLOR_BGR2RGB)); ax1[1].set_title(args.method, fontsize=10)
        
        ax1[0].axis('off'); ax1[1].axis('off'); 
        plt.tight_layout(); plt.savefig(saving_dir+img_name, bbox_inches='tight'); plt.close("all")
  
        res_df.loc[idx, 'fileName']     = img_name
        iou_value = -1; dice_value = -1
        for iou_thrsh in args.iou_thresh:
            binary_gradcam_mask = torch.tensor((grayscale_cam > iou_thrsh).astype(np.float32))
            
            # Calculate IoU
            iou_value, dice_value = calc_iou_dice(binary_gradcam_mask, mask_tensor)
            print(f'IoU(OD, Grad-CAM) with {iou_thrsh} threshold = {iou_value:.3f}, Dice score = {dice_value:.3f}')
   
            # -------------------------------------- Save results
            if not os.path.exists(saving_dir+f'masks_{iou_thrsh}/'): 
                os.makedirs(saving_dir+f'masks_{iou_thrsh}/')  

            fig = plt.figure(); plt.imshow(binary_gradcam_mask, cmap='gray'); plt.axis('off'); plt.tight_layout(); plt.savefig(saving_dir+f'masks_{iou_thrsh}/gradCAM_'+img_name)
            fig = plt.figure(); plt.imshow(mask_tensor, cmap='gray'); plt.axis('off'); plt.tight_layout(); plt.savefig(saving_dir+f'masks_{iou_thrsh}/mask_'+img_name)
        
            res_df.loc[idx, f'IoU_{iou_thrsh}']   = iou_value
            res_df.loc[idx, f'Dice_{iou_thrsh}']  = dice_value
    
    
    res_df.loc[idx, 'experiment']   = save_name 
    res_df.to_csv(os.path.join(args.save_dir_res, save_name.replace('/','.csv')), index=False, sep=',')
    # print(f'Mean IoU = {res_df.IoU.mean()}, Mean Dice = {res_df.Dice.mean()}')

    non_numeric_columns = ['fileName', 'model_name', 'experiment']
    numeric_df = res_df.drop(columns=non_numeric_columns)

    mean_per_column = numeric_df.mean()
    print(mean_per_column)
    
    
    