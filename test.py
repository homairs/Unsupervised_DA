import os
import random
import numpy as np
import torch.backends.cudnn as cudnn
import torch.utils.data
from torchvision import transforms
from data_loader import GetLoader
from torchvision import datasets
from fundusloader import fundus_dataset
from normalize_fundus import get_mean_sd_to_normalize_fundus


def test(dataset_name, image_size, model_dir, mu, sd, phase):
    assert dataset_name in ['MNIST', 'mnist_m', 'IODA_TVST', 'LAG', 'REFUGE', 'ORIGA', 'RIMEONE-DL', 'IODA_TVST_CROP']

    # model_root   = os.path.join('../main_dir/prediction/models')
    image_root = os.path.join('../dataset', dataset_name)

    cuda = True
    cudnn.benchmark = True
    batch_size = 128
    alpha = 0
    
    if cuda:
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        np.random.seed(0)
        random.seed(0)
        os.environ['PYTHONHASHSEED'] = str(0)
    

    """load data"""
    if dataset_name == 'MNIST' or dataset_name == 'mnist_m':
        img_transform_source = transforms.Compose([
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.1307,), std=(0.3081,))
        ])
    
        img_transform_target = transforms.Compose([
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))
        ])
    
        if dataset_name == 'mnist_m':
            test_list = os.path.join(image_root, 'mnist_m_test_labels.txt')
    
            dataset = GetLoader(
                data_root=os.path.join(image_root, 'mnist_m_test'),
                data_list=test_list,
                transform=img_transform_target
            )
        else:
            dataset = datasets.MNIST(
                root='../dataset',
                train=False,
                transform=img_transform_source,
            )
    
        dataloader = torch.utils.data.DataLoader(
            dataset=dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=8
        )
    else:
        # mu, sd = get_mean_sd_to_normalize_fundus(f'../dataset/{dataset_name}.csv', image_size) 
 
        img_transform_source = transforms.Compose([
                               transforms.ToTensor(),
                               transforms.Normalize(mu, sd)
                               ])
        dataset    = fundus_dataset(image_size, f'../dataset/{dataset_name}_{phase}.csv', img_transform_source)
        dataloader = torch.utils.data.DataLoader(dataset=dataset, batch_size=batch_size, shuffle=False, num_workers=0)


    """ test """

    my_net = torch.load(model_dir)
    my_net = my_net.eval()

    if cuda:
        my_net = my_net.cuda()

    len_dataloader = len(dataloader)
    data_target_iter = iter(dataloader)

    i = 0
    n_total = 0
    n_correct = 0

    while i < len_dataloader:

        # test model using target data
        data_target = data_target_iter.next()
        t_img, t_label = data_target

        batch_size = len(t_label)

        if cuda:
            t_img = t_img.cuda()
            t_label = t_label.cuda()

        class_output, _ = my_net(input_data=t_img, alpha=alpha)
        pred = class_output.data.max(1, keepdim=True)[1]
        n_correct += pred.eq(t_label.data.view_as(pred)).cpu().sum()
        n_total += batch_size

        i += 1

    accu = n_correct.data.numpy() * 1.0 / n_total

    return accu
