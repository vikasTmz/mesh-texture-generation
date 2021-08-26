import torch
import torch.nn as nn
from torchvision import models

from mesh2tex.geometry.pointnet import DGCNNResnetConv


class Resnet18(nn.Module):
    ''' ResNet-18 conditioning network.
    '''
    def __init__(self, z_dim=128, dim=6, normalize=True, use_linear=True):
        ''' Initialization

        Args:
            z_dim (int): output dimension of the latent embedding
            normalize (bool): whether the input images should be normalized
            use_linear (bool): whether a final linear layer should be used
        '''
        super().__init__()
        self.normalize = normalize
        self.use_linear = use_linear
        self.features = models.resnet18(pretrained=True)
        replace_identity = True

        if replace_identity:
            # self.features.conv1 = nn.Identity()
            # self.features.bn1 = nn.Identity()
            # self.features.relu = nn.Identity()
            self.features.maxpool = nn.MaxPool2d(kernel_size=1, stride=1)
            #nn.Identity()

            # self.features.layer1 = nn.Identity()
            # self.features.layer2 = nn.Identity()
            # self.features.layer3 = nn.Identity()
            # self.features.layer4 = nn.Identity()

            self.features.avgpool = nn.Identity()
            self.features.fc = nn.Identity() #nn.Sequential()

        if use_linear:
            self.fc = nn.Linear(512, z_dim)
        elif z_dim == 512:
            self.fc = nn.Sequential()
        else:
            raise ValueError('z_dim must be 512 if use_linear is False')

    def forward(self, x):
        if self.normalize:
            x = normalize_imagenet(x)
        net = self.features(x)
        print(net.size(), x.size())
        exit()
        out = self.fc(net)

        # ValidIdx = torch.where(torch.all(x != [0,0,0], axis=-1))
        ValidIdx = torch.nonzero(x)
        net = net.view(net.size(0),x.size(2),x.size(3))
        # net = net[:,ValidIdx[0], ValidIdx[1]]
        print("NET sIZE = ",net.size(), ValidIdx.size())

        image_descr = {
            'global': out,
            'local': None,
            'activations': net,
        }

        return image_descr

def normalize_imagenet(x):
    x = x.clone()
    x[:, 0] = (x[:, 0] - 0.485) / 0.229
    x[:, 1] = (x[:, 1] - 0.456) / 0.224
    x[:, 2] = (x[:, 2] - 0.406) / 0.225
    return x

class PatchFeatureExtractor(nn.Module):
    ''' Extract Features from Patches
    '''
    def __init__(self, z_dim=128, dim=6, normalize=True, use_linear=True):
        ''' Initialization
        '''
        super().__init__()
        norm_layer = nn.BatchNorm2d
        use_bias = norm_layer == nn.InstanceNorm2d

        # the number of filters in the last conv layer
        ngf = 64
        n_downsampling = 2
        n_blocks = 3

        model = [nn.Conv2d(3, ngf, kernel_size=7, padding=0, bias=use_bias),
                 norm_layer(ngf),
                 nn.ReLU(True)]

        # for i in range(n_downsampling):  # add downsampling layers
        #     mult = 2 ** i
        #     model += [nn.Conv2d(ngf * mult, ngf * mult * 2, 
        #                 kernel_size=3, stride=2, padding=1, bias=use_bias),
        #               norm_layer(ngf * mult * 2),
        #               nn.ReLU(True)]

        self.model = nn.Sequential(*model)
        self.fc = nn.Linear(512, 3)

    def _print(self, _x, msg):
        print(msg, _x.size())

    def forward(self, x, random_patches=None):
        print("Input image dimension = ", x.size())
        # ValidIdx = x == 0
        # ValidIdx = torch.nonzero(ValidIdx, as_tuple=False)
        # ValidIdx = ValidIdx.reshape(4,-1)
        # ValidIdx = ValidIdx[torch.arange(ValidIdx.size(0))!=1]
        # ValidIdx = torch.unique(ValidIdx, dim=1)
        print("Random patches size = ", random_patches.size())
        b,n,c,pw,ph = random_patches.size()
        random_patches = random_patches.view(b*n,c,pw,ph)
        print("Random patches size = ", random_patches.size())
        out = self.model(random_patches)
        print("Patch extractor 1 = ",out.size())
        # out = self.fc(out)
        # print("Patch extractor 2 = ",out.size())
        exit()
        image_descr = {
            'global': None,
            'local': None,
            'activations': out,
        }

        return image_descr

class DGCNNImageResnetConv(DGCNNResnetConv):
  def __init__(self, z_dim=128, dim=12, hidden_dim=128):
    super().__init__() 

