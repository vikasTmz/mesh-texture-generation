import os
import sys
import copy
import math
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F
from mesh2tex.layers import EqualizedLR
from mesh2tex.layers import ResnetBlockFC, ResnetBlockConv1D, ResnetBlockConv2d

def knn(x, k):
    inner = -2*torch.matmul(x.transpose(2, 1), x)
    xx = torch.sum(x**2, dim=1, keepdim=True)
    pairwise_distance = -xx - inner - xx.transpose(2, 1)
 
    idx = pairwise_distance.topk(k=k, dim=-1)[1]   # (batch_size, num_points, k)
    return idx


def get_graph_feature(x, k=20, idx=None):
    batch_size = x.size(0)
    num_points = x.size(2)
    x = x.view(batch_size, -1, num_points)
    if idx is None:
        idx = knn(x, k=k)   # (batch_size, num_points, k)
    device = torch.device('cuda')

    idx_base = torch.arange(0, batch_size, device=device).view(-1, 1, 1)*num_points

    idx = idx + idx_base

    idx = idx.view(-1)
 
    _, num_dims, _ = x.size()

    x = x.transpose(2, 1).contiguous()   # (batch_size, num_points, num_dims)  -> (batch_size*num_points, num_dims) #   batch_size * num_points * k + range(0, batch_size*num_points)
    feature = x.view(batch_size*num_points, -1)[idx, :]
    feature = feature.view(batch_size, num_points, k, num_dims) 
    x = x.view(batch_size, num_points, 1, num_dims).repeat(1, 1, k, 1)
    
    feature = torch.cat((feature-x, x), dim=3).permute(0, 3, 1, 2).contiguous()
  
    return feature


# class PointNet(nn.Module):
#     def __init__(self, args, output_channels=40):
#         super(PointNet, self).__init__()
#         self.args = args
#         self.conv1 = nn.Conv1d(3, 64, kernel_size=1, bias=False)
#         self.conv2 = nn.Conv1d(64, 64, kernel_size=1, bias=False)
#         self.conv3 = nn.Conv1d(64, 64, kernel_size=1, bias=False)
#         self.conv4 = nn.Conv1d(64, 128, kernel_size=1, bias=False)
#         self.conv5 = nn.Conv1d(128, args.emb_dims, kernel_size=1, bias=False)
#         self.bn1 = nn.BatchNorm1d(64)
#         self.bn2 = nn.BatchNorm1d(64)
#         self.bn3 = nn.BatchNorm1d(64)
#         self.bn4 = nn.BatchNorm1d(128)
#         self.bn5 = nn.BatchNorm1d(args.emb_dims)
#         self.linear1 = nn.Linear(args.emb_dims, 512, bias=False)
#         self.bn6 = nn.BatchNorm1d(512)
#         self.dp1 = nn.Dropout()
#         self.linear2 = nn.Linear(512, output_channels)

#     def forward(self, x):
#         x = F.relu(self.bn1(self.conv1(x)))
#         x = F.relu(self.bn2(self.conv2(x)))
#         x = F.relu(self.bn3(self.conv3(x)))
#         x = F.relu(self.bn4(self.conv4(x)))
#         x = F.relu(self.bn5(self.conv5(x)))
#         x = F.adaptive_max_pool1d(x, 1).squeeze()
#         x = F.relu(self.bn6(self.linear1(x)))
#         x = self.dp1(x)
#         x = self.linear2(x)
#         return x

class SimplePointnet(nn.Module):
    def __init__(self, c_dim=128, hidden_dim=128,
                 leaky=False, eq_lr=False):
        super().__init__()
        # Attributes
        self.c_dim = c_dim
        self.eq_lr = eq_lr

        # Activation function
        if not leaky:
            self.actvn = F.relu
            self.pool = maxpool
        else:
            self.actvn = lambda x: F.leaky_relu(x, 0.2)
            self.pool = avgpool

        # Submodules
        self.conv_p = nn.Conv1d(6, 2*hidden_dim, 1)
        self.conv_0 = nn.Conv1d(2*hidden_dim, hidden_dim, 1)
        self.conv_1 = nn.Conv1d(2*hidden_dim, hidden_dim, 1)
        self.conv_2 = nn.Conv1d(2*hidden_dim, hidden_dim, 1)
        self.conv_3 = nn.Conv1d(2*hidden_dim, hidden_dim, 1)
        self.fc_c = nn.Linear(hidden_dim, c_dim)

        if self.eq_lr:
            self.conv_p = EqualizedLR(self.conv_p)
            self.conv_0 = EqualizedLR(self.conv_0)
            self.conv_1 = EqualizedLR(self.conv_1)
            self.conv_2 = EqualizedLR(self.conv_2)
            self.conv_3 = EqualizedLR(self.conv_3)
            self.fc_c = EqualizedLR(self.fc_c)

    def forward(self, geometry):
        p = geometry['points']
        n = geometry['normals']

        # Encode position into batch_size x F x T
        pn = torch.cat([p, n], dim=1)
        net = self.conv_p(pn)

        # Always pool to batch_size x F x 1,
        # expand to batch_size x F x T
        # and concatenate to batch_size x 2F x T
        net = self.conv_0(self.actvn(net))
        pooled = self.pool(net, dim=2, keepdim=True)
        pooled = pooled.expand(net.size())
        net = torch.cat([net, pooled], dim=1)

        net = self.conv_1(self.actvn(net))
        pooled = self.pool(net, dim=2, keepdim=True)
        pooled = pooled.expand(net.size())
        net = torch.cat([net, pooled], dim=1)

        net = self.conv_2(self.actvn(net))
        pooled = self.pool(net, dim=2, keepdim=True)
        pooled = pooled.expand(net.size())
        net = torch.cat([net, pooled], dim=1)

        net = self.conv_3(self.actvn(net))

        # Recude to  batch_size x F
        net = self.pool(net, dim=2)

        c = self.fc_c(self.actvn(net))

        geom_descr = {
            'global': c,
        }

        return geom_descr


class ResnetPointnet(nn.Module):
    def __init__(self, c_dim=128, dim=6, hidden_dim=128):
        super().__init__()
        self.c_dim = c_dim

        self.fc_pos = nn.Linear(dim, 2*hidden_dim)
        self.block_0 = ResnetBlockFC(2*hidden_dim, hidden_dim)
        self.block_1 = ResnetBlockFC(2*hidden_dim, hidden_dim)
        self.block_2 = ResnetBlockFC(2*hidden_dim, hidden_dim)
        self.block_3 = ResnetBlockFC(2*hidden_dim, hidden_dim)
        self.block_4 = ResnetBlockFC(2*hidden_dim, hidden_dim)
        self.fc_c = nn.Linear(hidden_dim, c_dim)

        self.actvn = nn.ReLU()
        self.pool = maxpool

    def forward(self, geometry):
        p = geometry['points']
        n = geometry['normals']
        batch_size, T, D = p.size()

        pn = torch.cat([p, n], dim=1)
        # output size: B x T X F
        net = self.fc_pos(pn)
        net = self.block_0(net)
        pooled = self.pool(net, dim=1, keepdim=True).expand(net.size())
        net = torch.cat([net, pooled], dim=2)

        net = self.block_1(net)
        pooled = self.pool(net, dim=1, keepdim=True).expand(net.size())
        net = torch.cat([net, pooled], dim=2)

        net = self.block_2(net)
        pooled = self.pool(net, dim=1, keepdim=True).expand(net.size())
        net = torch.cat([net, pooled], dim=2)

        net = self.block_3(net)
        pooled = self.pool(net, dim=1, keepdim=True).expand(net.size())
        net = torch.cat([net, pooled], dim=2)

        net = self.block_4(net)

        # Recude to  B x F
        net = self.pool(net, dim=1)

        c = self.fc_c(self.actvn(net))

        return c


class ResnetPointnetConv(nn.Module):
    def __init__(self, c_dim=128, dim=6, hidden_dim=128):
        super().__init__()
        self.c_dim = c_dim

        self.fc_pos = nn.Conv1d(dim, 2*hidden_dim, 1)
        self.block_0 = ResnetBlockConv1D(2*hidden_dim, hidden_dim)
        self.block_1 = ResnetBlockConv1D(2*hidden_dim, hidden_dim)
        self.block_2 = ResnetBlockConv1D(2*hidden_dim, hidden_dim)
        self.block_3 = ResnetBlockConv1D(2*hidden_dim, hidden_dim)
        self.block_4 = ResnetBlockConv1D(2*hidden_dim, hidden_dim)
        self.fc_c = nn.Linear(hidden_dim, c_dim)

        self.actvn = nn.ReLU()
        self.pool = maxpool

    def forward(self, geometry):
        p = geometry['points']
        n = geometry['normals']
        batch_size, T, D = p.size()

        pn = torch.cat([p, n], dim=1)
        # output size: B x T X F
        net = self.fc_pos(pn)
        net = self.block_0(net)
        pooled = self.pool(net, dim=2, keepdim=True).expand(net.size())
        net = torch.cat([net, pooled], dim=1)

        net = self.block_1(net)
        pooled = self.pool(net, dim=2, keepdim=True).expand(net.size())
        net = torch.cat([net, pooled], dim=1)

        net = self.block_2(net)
        pooled = self.pool(net, dim=2, keepdim=True).expand(net.size())
        net = torch.cat([net, pooled], dim=1)

        net = self.block_3(net)
        pooled = self.pool(net, dim=2, keepdim=True).expand(net.size())
        net = torch.cat([net, pooled], dim=1)

        net = self.block_4(net)
        
        # Recude to  B x F
        net = self.pool(net, dim=2)

        c = self.fc_c(self.actvn(net))

        geom_descr = {
            'global': c,
        }

        return geom_descr


def maxpool(x, dim=-1, keepdim=False):
    out, _ = x.max(dim=dim, keepdim=keepdim)
    return out


def avgpool(x, dim=-1, keepdim=False):
    out = x.mean(dim=dim, keepdim=keepdim)
    return out

class DGCNN(nn.Module):
    def __init__(self, c_dim=128, dim=12, hidden_dim=128):
        super(DGCNN, self).__init__()
        
        dropout = 0.5
        k = 20
        output_channels = 40
        emb_dims = 1024
        self.k = k
        
        self.bn1 = nn.BatchNorm2d(64)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(128)
        self.bn4 = nn.BatchNorm2d(256)
        self.bn5 = nn.BatchNorm1d(emb_dims)

        self.conv1 = nn.Sequential(nn.Conv2d(dim, 64, kernel_size=1, bias=False),
                                   self.bn1,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv2 = nn.Sequential(nn.Conv2d(64*2, 64, kernel_size=1, bias=False),
                                   self.bn2,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv3 = nn.Sequential(nn.Conv2d(64*2, 128, kernel_size=1, bias=False),
                                   self.bn3,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv4 = nn.Sequential(nn.Conv2d(128*2, 256, kernel_size=1, bias=False),
                                   self.bn4,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.conv5 = nn.Sequential(nn.Conv1d(512, emb_dims, kernel_size=1, bias=False),
                                   self.bn5,
                                   nn.LeakyReLU(negative_slope=0.2))
        self.linear1 = nn.Linear(emb_dims*2, 512, bias=False)
        # self.bn6 = nn.BatchNorm1d(512)
        # self.dp1 = nn.Dropout(p=dropout)
        # self.linear2 = nn.Linear(512, 256)
        # self.bn7 = nn.BatchNorm1d(256)
        # self.dp2 = nn.Dropout(p=dropout)
        # self.linear3 = nn.Linear(256, output_channels)

    def forward(self, geometry):
        p = geometry['points']
        n = geometry['normals']
        batch_size, T, D = p.size()

        x = torch.cat([p, n], dim=1)

        # batch_size = x.size(0)
        x = get_graph_feature(x, k=self.k)
        x = self.conv1(x)
        x1 = x.max(dim=-1, keepdim=False)[0]

        x = get_graph_feature(x1, k=self.k)
        x = self.conv2(x)
        x2 = x.max(dim=-1, keepdim=False)[0]

        x = get_graph_feature(x2, k=self.k)
        x = self.conv3(x)
        x3 = x.max(dim=-1, keepdim=False)[0]

        x = get_graph_feature(x3, k=self.k)
        x = self.conv4(x)
        x4 = x.max(dim=-1, keepdim=False)[0]
        print("x4 size : ", x4.size())
        # call get_grpah features to get local features for each point

        x = torch.cat((x1, x2, x3, x4), dim=1)
        print("x size after cat: ", x.size())

        x = self.conv5(x)
        print("x size after conv5: ", x.size())

        x1 = F.adaptive_max_pool1d(x, 1).view(batch_size, -1)
        x2 = F.adaptive_avg_pool1d(x, 1).view(batch_size, -1)
        x = torch.cat((x1, x2), 1)
        x = self.linear1(x)
        # if x.size(0) > 1:        
        #     x = self.bn6(x)
        # x = F.leaky_relu(x, negative_slope=0.2)
        # x = self.dp1(x)
        # x = self.linear2(x)
        # if x.size(0) > 1: 
        #     x = self.bn7(x)
        # x = F.leaky_relu(x, negative_slope=0.2)
        # x = self.dp2(x)
        # x = self.linear3(x)

        geom_descr = {
            'global': x,
        }

        return geom_descr

class DGCNNResnetConv(nn.Module):
    def __init__(self, c_dim=128, dim=12, hidden_dim=128):
        super(DGCNNResnetConv, self).__init__()
        
        dropout = 0.5
        k = 20
        output_channels = 40
        emb_dims = 1024
        self.k = k
        
        self.bn1 = nn.BatchNorm2d(64)
        self.bn2 = nn.BatchNorm2d(64)
        self.bn3 = nn.BatchNorm2d(128)
        self.bn4 = nn.BatchNorm2d(256)
        self.bn5 = nn.BatchNorm1d(emb_dims)

        # self.conv1 = nn.Sequential(nn.Conv2d(12, 64, kernel_size=1, bias=False),
        #                            self.bn1,
        #                            nn.LeakyReLU(negative_slope=0.2))
        self.block_1 = ResnetBlockConv2d(dim, 64, 
            kernel_size=1, is_bias=False, actvn=lambda x: F.leaky_relu(x, 0.2))
        self.block_2 = ResnetBlockConv2d(64*2, 64, 
            kernel_size=1, is_bias=False, actvn=lambda x: F.leaky_relu(x, 0.2))
        self.block_3 = ResnetBlockConv2d(64*2, 128, 
            kernel_size=1, is_bias=False, actvn=lambda x: F.leaky_relu(x, 0.2))
        self.block_4 = ResnetBlockConv2d(128*2, 256, 
            kernel_size=1, is_bias=False, actvn=lambda x: F.leaky_relu(x, 0.2))
        self.block_5 = ResnetBlockConv1D(512, emb_dims)

        self.linear1 = nn.Linear(emb_dims*2, 512, bias=False)
        # self.bn6 = nn.BatchNorm1d(512)
        # self.dp1 = nn.Dropout(p=dropout)
        # self.linear2 = nn.Linear(512, 256)
        # self.bn7 = nn.BatchNorm1d(256)
        # self.dp2 = nn.Dropout(p=dropout)
        # self.linear3 = nn.Linear(256, output_channels)

    def forward(self, geometry):
        p = geometry['points']
        n = geometry['normals']
        batch_size, T, D = p.size()

        x = torch.cat([p, n], dim=1)
        # batch_size = x.size(0)
        x = get_graph_feature(x, k=self.k)
        x = self.block_1(x)
        x1 = x.max(dim=-1, keepdim=False)[0]

        x = get_graph_feature(x1, k=self.k)
        x = self.block_2(x)
        x2 = x.max(dim=-1, keepdim=False)[0]

        x = get_graph_feature(x2, k=self.k)
        x = self.block_3(x)
        x3 = x.max(dim=-1, keepdim=False)[0]

        x = get_graph_feature(x3, k=self.k)
        x = self.block_4(x)
        x4 = x.max(dim=-1, keepdim=False)[0]
        # call get_grpah features to get local features for each point

        x = torch.cat((x1, x2, x3, x4), dim=1)

        x = self.block_5(x)

        x1 = F.adaptive_max_pool1d(x, 1).view(batch_size, -1)
        x2 = F.adaptive_avg_pool1d(x, 1).view(batch_size, -1)
        x = torch.cat((x1, x2), 1)
        x = self.linear1(x)
        # if x.size(0) > 1:        
        #     x = self.bn6(x)
        # x = F.leaky_relu(x, negative_slope=0.2)
        # x = self.dp1(x)
        # x = self.linear2(x)
        # if x.size(0) > 1: 
        #     x = self.bn7(x)
        # x = F.leaky_relu(x, negative_slope=0.2)
        # x = self.dp2(x)
        # x = self.linear3(x)

        geom_descr = {
            'global': x,
            'local': x3,
        }

        return geom_descr

