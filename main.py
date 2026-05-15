import random
import os
import sys
import csv
import argparse
import torch.backends.cudnn as cudnn
import torch.optim as optim
import torch.utils.data
import numpy as np
from data_loader import GetLoader
from torchvision import datasets
from torchvision import transforms
from model import CNNModel, FundusCNNModel64, FundusCNNModel224, ResNet18Model, ResNet50Model
from test import test
from validate import validate
from fundusloader import fundus_dataset
from pytz import timezone
from datetime import datetime
import matplotlib.pyplot as plt
from normalize_fundus import get_mean_sd_to_normalize_fundus



def getOutFileName():
    now_CDT = datetime.now(timezone('America/Chicago'))
    current_time = now_CDT.strftime("%y-%m-%d_%H-%M-%S")
    return current_time

exp_name = getOutFileName()

parser = argparse.ArgumentParser(description='Meta model Evaluation')
parser.add_argument("--src_data",     type=str,   default='MNIST') 
parser.add_argument("--trgt_data",    type=str,   default='mnist_m') 
parser.add_argument("--archit",       type=str,   default='CNN', choices=['CNN', 'ResNet18', 'ResNet50']) 
parser.add_argument('--img_sz', default=32,      type=int,   help='input image size')
parser.add_argument('--n_epoch', default=1,      type=int,   help='total epochs to run')
parser.add_argument('--batch_size', default=128,  type=int,   help='batch size')
parser.add_argument('--lr', default=1e-3,        type=float, help='learning rate')
parser.add_argument('--wd', default=0,        type=float, help='Weight decay for regularization')
parser.add_argument("--solver",       type=str,   default='adam') 
parser.add_argument('--slope', default=3,        type=float, help='learning rate')
parser.add_argument("--hflip", dest="hflip", action='store_true')
parser.add_argument("--colorjit", dest="colorjit", action='store_true')
parser.add_argument('--rot', default=0, type=float,   help='rotation angle for augmentation')
parser.add_argument('--trn', default=0, type=float,  help='translation amount for augmentation')


args = parser.parse_args()

source_dataset_name = args.src_data
target_dataset_name = args.trgt_data
source_image_root = os.path.join('../dataset', source_dataset_name)
target_image_root = os.path.join('../dataset', target_dataset_name)
model_name = f't{target_dataset_name}_s{source_dataset_name}_{exp_name}'
model_path = os.path.join('../main_dir/prediction/models/', model_name)

cuda            = torch.cuda.is_available()
cudnn.benchmark = True
lr         = args.lr
wd         = args.wd
solver     = args.solver
slope      = args.slope
batch_size = args.batch_size
image_size = args.img_sz
n_epoch    = args.n_epoch
archit     = args.archit

if cuda:
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(0)
    random.seed(0)
    os.environ['PYTHONHASHSEED'] = str(0)

#============= load data
mu_s, sd_s   = get_mean_sd_to_normalize_fundus(f'../dataset/{source_dataset_name}.csv', image_size) 
mu_t, sd_t   = get_mean_sd_to_normalize_fundus(f'../dataset/{target_dataset_name}.csv', image_size) 

img_transform_source = transforms.Compose([])    

if args.hflip:
    img_transform_source.transforms.append(transforms.RandomHorizontalFlip())
if args.colorjit:
    img_transform_source.transforms.append(transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0, hue=0))
    
img_transform_source.transforms.append(transforms.RandomAffine(degrees=(args.rot,args.rot), translate=(args.trn, args.trn)))
img_transform_source.transforms.append(transforms.ToTensor())
img_transform_source.transforms.append(transforms.Normalize(mu_s, sd_s))


img_transform_target = transforms.Compose([
                        transforms.ToTensor(),
                        transforms.Normalize(mu_t, sd_t)
                       ])

dataset_source  = fundus_dataset(image_size, f'../dataset/{source_dataset_name}_train.csv', img_transform_source)
dataset_target  = fundus_dataset(image_size, f'../dataset/{target_dataset_name}_train.csv', img_transform_target)

dataloader_source  = torch.utils.data.DataLoader(dataset=dataset_source, batch_size=batch_size, shuffle=True, num_workers=0)
dataloader_target  = torch.utils.data.DataLoader(dataset=dataset_target, batch_size=batch_size, shuffle=True, num_workers=0)
print(f'TRAIN DATA: Source loeader length= {len(dataloader_source)}, Target loeader length= {len(dataloader_target)}')
    
#============= load model
if archit == 'CNN':
    my_net = CNNModel()
elif archit == 'CNN64':
    my_net = FundusCNNModel64()
elif archit == 'CNN224':
    my_net = FundusCNNModel224()
elif archit == 'ResNet18':
    my_net = ResNet18Model()
elif archit == 'ResNet50':
    my_net = ResNet50Model()
        
# setup optimizer
if solver == 'SGD':
    optimizer = optim.SGD(my_net.parameters(), lr=lr, weight_decay=wd)
elif solver == 'Adam':
    optimizer = optim.Adam(my_net.parameters(), lr=lr, weight_decay=wd)

loss_class  = torch.nn.NLLLoss()
loss_domain = torch.nn.NLLLoss()

if cuda:
    my_net = my_net.cuda()
    loss_class = loss_class.cuda()
    loss_domain = loss_domain.cuda()

for p in my_net.parameters():
    p.requires_grad = True



logname = os.path.join('../main_dir/prediction/results', f't{target_dataset_name}_s{source_dataset_name}_{exp_name}.csv')
if not os.path.exists(logname):
    with open(logname, 'w') as logfile:
        logwriter = csv.writer(logfile, delimiter=',')
        logwriter.writerow(['epoch', 'loss_total', 'CL_loss_s', 'domain_loss_s', 'domain_loss_t', 'src_val_acc', 'trgt_val_acc', 'archit', 'solver', 'slope', 'img_sz', 'n_epoch', 'batch_size', 'lr', 'wd', 'alpha', 'src_data', 'trgt_data', 'version', 'img_transform_source', 'img_transform_target'])


# training
best_accu_s = 0.0
accu_s      = 0.0
accu_t      = 0.0
for epoch in range(n_epoch):

    len_dataloader   = min(len(dataloader_source), len(dataloader_target))
    data_source_iter = iter(dataloader_source)
    data_target_iter = iter(dataloader_target)

    for i in range(len_dataloader):

        p = float(i + epoch * len_dataloader) / n_epoch / len_dataloader
        alpha = 2. / (1. + np.exp(-slope * p)) - 1

        # training model using source data
        data_source  = data_source_iter.next()
        s_img, s_label, _ = data_source
        
        if i == 0 and epoch == 0:
            plt.close(); plt.imshow(s_img[0].permute(1, 2, 0)); plt.tight_layout(); plt.savefig(f'../main_dir/prediction/results/{source_dataset_name}.png') #  plt.imshow(xs[0,0,...]);


        my_net.zero_grad()
        bs = len(s_label)

        domain_label = torch.zeros(bs).long()

        if cuda:
            s_img = s_img.cuda()
            s_label = s_label.cuda()
            domain_label = domain_label.cuda()

        class_output, domain_output = my_net(input_data=s_img, alpha=alpha)
        err_s_label  = loss_class(class_output, s_label)
        err_s_domain = loss_domain(domain_output, domain_label)

        # training model using target data
        data_target  = data_target_iter.next()
        t_img, _, _ = data_target
        
        if i == 0 and epoch == 0:
            plt.close(); plt.imshow(t_img[0].permute(1, 2, 0)); plt.tight_layout(); plt.savefig(f'../main_dir/prediction/results/{target_dataset_name}.png') #  plt.imshow(xs[0,0,...]);


        bs = len(t_img)

        domain_label = torch.ones(bs).long()

        if cuda:
            t_img = t_img.cuda()
            domain_label = domain_label.cuda()

        _, domain_output = my_net(input_data=t_img, alpha=alpha)
        err_t_domain = loss_domain(domain_output, domain_label)
        err = err_t_domain + err_s_domain + err_s_label
        err.backward()
        optimizer.step()

        sys.stdout.write('\r *Training phase* - epoch: %d, [iter: %d / all %d], err_s_label: %f, err_s_domain: %f, err_t_domain: %f' \
              % (epoch, i + 1, len_dataloader, err_s_label.data.cpu().numpy(),
                 err_s_domain.data.cpu().numpy(), err_t_domain.data.cpu().item()))
        sys.stdout.flush()
    # torch.save(my_net, model_path+'_late.pth')


    if epoch >= 20 and epoch % 20 == 0:
        torch.save(my_net,  model_path+'_late.pth')
        print('\n')
        val_accu_s = test(source_dataset_name, image_size, model_path+'_late.pth', mu_s, sd_s, 'val')
        print('Accuracy on the SOURCE: %s dataset: %f' % (source_dataset_name, val_accu_s))
        val_accu_t = test(target_dataset_name, image_size, model_path+'_late.pth', mu_t, sd_t, 'val')
        print('Accuracy on the TARGET: %s dataset: %f\n' % (target_dataset_name, val_accu_t))
        
        if val_accu_s > best_accu_s:
            best_accu_s = val_accu_s
            best_accu_t = val_accu_t
            print(f'acc improved ====> best_accu_s= {best_accu_s:.3f}, best_accu_t= {best_accu_t:.3f}')
            torch.save(my_net, model_path+'_best.pth')
    
        with open(logname, 'a') as logfile:
            logwriter = csv.writer(logfile, delimiter=',')
            logwriter.writerow([epoch, err.cpu().data.numpy(), err_s_label.cpu().data.numpy(), err_s_domain.cpu().data.numpy(), err_t_domain.cpu().data.numpy(), val_accu_s, val_accu_t, archit, solver, slope, image_size, n_epoch, batch_size, lr, wd, alpha, source_dataset_name, target_dataset_name, 'ORIGINAL', img_transform_source, img_transform_target])



# print('============ Summary ============= \n')
# print('Accuracy of the %s dataset: %f' % (source_dataset_name, best_accu_s))
# print('Accuracy of the %s dataset: %f' % (target_dataset_name, best_accu_t))
# print('Corresponding model was save in ' + model_path)







