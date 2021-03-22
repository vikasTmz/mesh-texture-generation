import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mesh2tex import common
from mesh2tex.layers import (
    ResnetBlockPointwise,
    EqualizedLR,
    Siren,
    Sine
)


class DecoderEachLayerC(nn.Module):
    def __init__(self, c_dim=128, z_dim=128, dim=3,
                 hidden_size=128, leaky=True, 
                 resnet_leaky=True, eq_lr=False):
        super().__init__()
        self.c_dim = c_dim
        self.eq_lr = eq_lr

        # Submodules
        if not leaky:
            self.actvn = F.relu
        else:
            self.actvn = lambda x: F.leaky_relu(x, 0.2)

        if not resnet_leaky:
            self.resnet_actvn = F.relu
        else:
            self.resnet_actvn = lambda x: F.leaky_relu(x, 0.2)

        self.conv_p = nn.Conv1d(dim, hidden_size, 1)

        self.block0 = ResnetBlockPointwise(
            hidden_size, actvn=self.resnet_actvn, eq_lr=eq_lr)
        self.block1 = ResnetBlockPointwise(
            hidden_size, actvn=self.resnet_actvn, eq_lr=eq_lr)
        self.block2 = ResnetBlockPointwise(
            hidden_size, actvn=self.resnet_actvn, eq_lr=eq_lr)
        self.block3 = ResnetBlockPointwise(
            hidden_size, actvn=self.resnet_actvn, eq_lr=eq_lr)
        self.block4 = ResnetBlockPointwise(
            hidden_size, actvn=self.resnet_actvn, eq_lr=eq_lr)

        self.fc_cz_0 = nn.Linear(c_dim + z_dim, hidden_size)
        self.fc_cz_1 = nn.Linear(c_dim + z_dim, hidden_size)
        self.fc_cz_2 = nn.Linear(c_dim + z_dim, hidden_size)
        self.fc_cz_3 = nn.Linear(c_dim + z_dim, hidden_size)
        self.fc_cz_4 = nn.Linear(c_dim + z_dim, hidden_size)

        self.conv_out = nn.Conv1d(hidden_size, 3, 1)

        if self.eq_lr:
            self.conv_p = EqualizedLR(self.conv_p)
            self.conv_out = EqualizedLR(self.conv_out)
            self.fc_cz_0 = EqualizedLR(self.fc_cz_0)
            self.fc_cz_1 = EqualizedLR(self.fc_cz_1)
            self.fc_cz_2 = EqualizedLR(self.fc_cz_2)
            self.fc_cz_3 = EqualizedLR(self.fc_cz_3)
            self.fc_cz_4 = EqualizedLR(self.fc_cz_4)

        # Initialization
        nn.init.zeros_(self.conv_out.weight)

    def forward(self, p, geom_descr, z, **kwargs):
        c = geom_descr['global']
        batch_size, D, T = p.size()

        cz = torch.cat([c, z], dim=1)
        net = self.conv_p(p)
        net = net + self.fc_cz_0(cz).unsqueeze(2)
        net = self.block0(net)
        net = net + self.fc_cz_1(cz).unsqueeze(2)
        net = self.block1(net)
        net = net + self.fc_cz_2(cz).unsqueeze(2)
        net = self.block2(net)
        net = net + self.fc_cz_3(cz).unsqueeze(2)
        net = self.block3(net)
        net = net + self.fc_cz_4(cz).unsqueeze(2)
        net = self.block4(net)

        out = self.conv_out(self.actvn(net))
        out = torch.sigmoid(out)

        return out

class DecoderEachLayerCLarger(nn.Module):
    def __init__(self, c_dim=128, z_dim=128, dim=3,
                 hidden_size=128, leaky=True, 
                 resnet_leaky=True, eq_lr=False):
        super().__init__()
        self.c_dim = c_dim
        self.eq_lr = eq_lr
        if not leaky:
            self.actvn = F.relu
        else:
            self.actvn = lambda x: F.leaky_relu(x, 0.2)
        
        if not resnet_leaky:
            self.resnet_actvn = F.relu
        else:
            self.resnet_actvn = lambda x: F.leaky_relu(x, 0.2)

        # Submodules
        self.conv_p = nn.Conv1d(dim, hidden_size, 1)

        self.block0 = ResnetBlockPointwise(
            hidden_size, actvn=self.resnet_actvn, eq_lr=eq_lr)
        self.block1 = ResnetBlockPointwise(
            hidden_size, actvn=self.resnet_actvn, eq_lr=eq_lr)
        self.block2 = ResnetBlockPointwise(
            hidden_size, actvn=self.resnet_actvn, eq_lr=eq_lr)
        self.block3 = ResnetBlockPointwise(
            hidden_size, actvn=self.resnet_actvn, eq_lr=eq_lr)
        self.block4 = ResnetBlockPointwise(
            hidden_size, actvn=self.resnet_actvn, eq_lr=eq_lr)
        self.block5 = ResnetBlockPointwise(
            hidden_size, actvn=self.resnet_actvn, eq_lr=eq_lr)
        self.block6 = ResnetBlockPointwise(
            hidden_size, actvn=self.resnet_actvn, eq_lr=eq_lr)

        self.fc_cz_0 = nn.Linear(c_dim + z_dim, hidden_size)
        self.fc_cz_1 = nn.Linear(c_dim + z_dim, hidden_size)
        self.fc_cz_2 = nn.Linear(c_dim + z_dim, hidden_size)
        self.fc_cz_3 = nn.Linear(c_dim + z_dim, hidden_size)
        self.fc_cz_4 = nn.Linear(c_dim + z_dim, hidden_size)
        self.fc_cz_5 = nn.Linear(c_dim + z_dim, hidden_size)
        self.fc_cz_6 = nn.Linear(c_dim + z_dim, hidden_size)

        self.conv_out = nn.Conv1d(hidden_size, 3, 1)

        if self.eq_lr:
            self.conv_p = EqualizedLR(self.conv_p)
            self.conv_out = EqualizedLR(self.conv_out)
            self.fc_cz_0 = EqualizedLR(self.fc_cz_0)
            self.fc_cz_1 = EqualizedLR(self.fc_cz_1)
            self.fc_cz_2 = EqualizedLR(self.fc_cz_2)
            self.fc_cz_3 = EqualizedLR(self.fc_cz_3)
            self.fc_cz_4 = EqualizedLR(self.fc_cz_4)
            self.fc_cz_5 = EqualizedLR(self.fc_cz_5)
            self.fc_cz_6 = EqualizedLR(self.fc_cz_6)

        # Initialization
        nn.init.zeros_(self.conv_out.weight)

    def forward(self, p, geom_descr, z, **kwargs):
        c = geom_descr['global']
        batch_size, D, T = p.size()
        

        cz = torch.cat([c, z], dim=1)
        #breakpoint()
        net = self.conv_p(p)
        net = net + self.fc_cz_0(cz).unsqueeze(2)
        net = self.block0(net)
        net = net + self.fc_cz_1(cz).unsqueeze(2)
        net = self.block1(net)
        net = net + self.fc_cz_2(cz).unsqueeze(2)
        net = self.block2(net)
        net = net + self.fc_cz_3(cz).unsqueeze(2)
        net = self.block3(net)
        net = net + self.fc_cz_4(cz).unsqueeze(2)
        net = self.block4(net)
        net = net + self.fc_cz_5(cz).unsqueeze(2)
        net = self.block5(net)
        net = net + self.fc_cz_6(cz).unsqueeze(2)
        net = self.block6(net)

        out = self.conv_out(self.actvn(net))
        out = torch.sigmoid(out)

        #raise SystemExit('check')
        return out


    
#~~~ \\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\\
# ORIGINAL DECODER (INCLUDING RESNET SHORTCUTS) BUT EXCLUDING THE ADDITION OF CONDITIONING FEATURES
# 21.02.18: using this to test if the addition of conditioning features is limiting the tests of over-fitting
# (Rationale: I'm pretty sure the conditioning image can shift across different viewpoints over the course of training)
# (NoC: 'no conditioning')
class DecoderEachLayerCLargerNoC(nn.Module):
    def __init__(self, c_dim=128, z_dim=128, dim=3,
                 hidden_size=128, leaky=True, 
                 resnet_leaky=True, eq_lr=False):
        super().__init__()
        self.c_dim = c_dim
        self.eq_lr = eq_lr
        if not leaky:
            self.actvn = F.relu
        else:
            self.actvn = lambda x: F.leaky_relu(x, 0.2)
        
        if not resnet_leaky:
            self.resnet_actvn = F.relu
        else:
            self.resnet_actvn = lambda x: F.leaky_relu(x, 0.2)

        # Submodules
        self.conv_p = nn.Conv1d(dim, hidden_size, 1)

        self.block0 = ResnetBlockPointwise(
            hidden_size, actvn=self.resnet_actvn, eq_lr=eq_lr)
        self.block1 = ResnetBlockPointwise(
            hidden_size, actvn=self.resnet_actvn, eq_lr=eq_lr)
        self.block2 = ResnetBlockPointwise(
            hidden_size, actvn=self.resnet_actvn, eq_lr=eq_lr)
        self.block3 = ResnetBlockPointwise(
            hidden_size, actvn=self.resnet_actvn, eq_lr=eq_lr)
        self.block4 = ResnetBlockPointwise(
            hidden_size, actvn=self.resnet_actvn, eq_lr=eq_lr)
        self.block5 = ResnetBlockPointwise(
            hidden_size, actvn=self.resnet_actvn, eq_lr=eq_lr)
        self.block6 = ResnetBlockPointwise(
            hidden_size, actvn=self.resnet_actvn, eq_lr=eq_lr)

        #self.fc_cz_0 = nn.Linear(c_dim + z_dim, hidden_size)
        #self.fc_cz_1 = nn.Linear(c_dim + z_dim, hidden_size)
        #self.fc_cz_2 = nn.Linear(c_dim + z_dim, hidden_size)
        #self.fc_cz_3 = nn.Linear(c_dim + z_dim, hidden_size)
        #self.fc_cz_4 = nn.Linear(c_dim + z_dim, hidden_size)
        #self.fc_cz_5 = nn.Linear(c_dim + z_dim, hidden_size)
        #self.fc_cz_6 = nn.Linear(c_dim + z_dim, hidden_size)

        self.conv_out = nn.Conv1d(hidden_size, 3, 1)

        if self.eq_lr:
            self.conv_p = EqualizedLR(self.conv_p)
            self.conv_out = EqualizedLR(self.conv_out)
            #self.fc_cz_0 = EqualizedLR(self.fc_cz_0)
            #self.fc_cz_1 = EqualizedLR(self.fc_cz_1)
            #self.fc_cz_2 = EqualizedLR(self.fc_cz_2)
            #self.fc_cz_3 = EqualizedLR(self.fc_cz_3)
            #self.fc_cz_4 = EqualizedLR(self.fc_cz_4)
            #self.fc_cz_5 = EqualizedLR(self.fc_cz_5)
            #self.fc_cz_6 = EqualizedLR(self.fc_cz_6)

        # Initialization
        nn.init.zeros_(self.conv_out.weight)

    def forward(self, p, geom_descr, z, **kwargs):
        c = geom_descr['global']
        batch_size, D, T = p.size()
        

        cz = torch.cat([c, z], dim=1)
        #breakpoint()
        net = self.conv_p(p)
        #net = net + self.fc_cz_0(cz).unsqueeze(2)
        net = self.block0(net)
        #net = net + self.fc_cz_1(cz).unsqueeze(2)
        net = self.block1(net)
        #net = net + self.fc_cz_2(cz).unsqueeze(2)
        net = self.block2(net)
        #net = net + self.fc_cz_3(cz).unsqueeze(2)
        net = self.block3(net)
        #net = net + self.fc_cz_4(cz).unsqueeze(2)
        net = self.block4(net)
        #net = net + self.fc_cz_5(cz).unsqueeze(2)
        net = self.block5(net)
        #net = net + self.fc_cz_6(cz).unsqueeze(2)
        net = self.block6(net)

        out = self.conv_out(self.actvn(net))
        out = torch.sigmoid(out)

        #breakpoint()
        #raise SystemExit('check')
        #print("###", torch.min(p[0,0,:]).item(), torch.max(p[0,0,:]).item(), torch.min(p[0,1,:]).item(),
         #     torch.max(p[0,1,:]).item(), torch.min(p[0,2,:]).item(), torch.max(p[0,2,:]).item(), sep="@")
        return out    

# Positional Encoding added to original DecoderEachLayerCLarger
class DecoderPE(nn.Module):
    def __init__(self, c_dim=128, z_dim=128, dim=3,
                 hidden_size=128, leaky=True, 
                 resnet_leaky=True, eq_lr=False):
        super().__init__()
        self.c_dim = c_dim
        self.eq_lr = eq_lr
        if not leaky:
            self.actvn = F.relu
        else:
            self.actvn = lambda x: F.leaky_relu(x, 0.2)
        
        if not resnet_leaky:
            self.resnet_actvn = F.relu
        else:
            self.resnet_actvn = lambda x: F.leaky_relu(x, 0.2)

        #!~!\\\
        self.PEL = 8
        inputLayer = dim*self.PEL*2
        self.max_posenc_log_scale =  8                
        bvals = 2.**np.arange(self.max_posenc_log_scale)
        bvals = np.reshape(np.eye(3)*bvals[:,None,None], [len(bvals)*3, 3])
        avals = np.ones((bvals.shape[0]))
        self.bvals = torch.from_numpy(bvals).cuda()
        self.avals = torch.from_numpy(avals).cuda()
            
        # Submodules
        self.conv_p = nn.Conv1d(inputLayer, hidden_size, 1)
        #---#///
        self.block0 = ResnetBlockPointwise(
            hidden_size, actvn=self.resnet_actvn, eq_lr=eq_lr)
        self.block1 = ResnetBlockPointwise(
            hidden_size, actvn=self.resnet_actvn, eq_lr=eq_lr)
        self.block2 = ResnetBlockPointwise(
            hidden_size, actvn=self.resnet_actvn, eq_lr=eq_lr)
        self.block3 = ResnetBlockPointwise(
            hidden_size, actvn=self.resnet_actvn, eq_lr=eq_lr)
        self.block4 = ResnetBlockPointwise(
            hidden_size, actvn=self.resnet_actvn, eq_lr=eq_lr)
        self.block5 = ResnetBlockPointwise(
            hidden_size, actvn=self.resnet_actvn, eq_lr=eq_lr)
        self.block6 = ResnetBlockPointwise(
            hidden_size, actvn=self.resnet_actvn, eq_lr=eq_lr)

        self.fc_cz_0 = nn.Linear(c_dim + z_dim, hidden_size)
        self.fc_cz_1 = nn.Linear(c_dim + z_dim, hidden_size)
        self.fc_cz_2 = nn.Linear(c_dim + z_dim, hidden_size)
        self.fc_cz_3 = nn.Linear(c_dim + z_dim, hidden_size)
        self.fc_cz_4 = nn.Linear(c_dim + z_dim, hidden_size)
        self.fc_cz_5 = nn.Linear(c_dim + z_dim, hidden_size)
        self.fc_cz_6 = nn.Linear(c_dim + z_dim, hidden_size)

        self.conv_out = nn.Conv1d(hidden_size, 3, 1)

        if self.eq_lr:
            self.conv_p = EqualizedLR(self.conv_p)
            self.conv_out = EqualizedLR(self.conv_out)
            self.fc_cz_0 = EqualizedLR(self.fc_cz_0)
            self.fc_cz_1 = EqualizedLR(self.fc_cz_1)
            self.fc_cz_2 = EqualizedLR(self.fc_cz_2)
            self.fc_cz_3 = EqualizedLR(self.fc_cz_3)
            self.fc_cz_4 = EqualizedLR(self.fc_cz_4)
            self.fc_cz_5 = EqualizedLR(self.fc_cz_5)
            self.fc_cz_6 = EqualizedLR(self.fc_cz_6)

        # Initialization
        nn.init.zeros_(self.conv_out.weight)

    def forward(self, p, geom_descr, z, **kwargs):
        c = geom_descr['global']
        batch_size, D, T = p.size()

        cz = torch.cat([c, z], dim=1)

        
        #!~!\\\
        osize = p.shape
        pts_flat = p.permute(2,0,1)
        pts_flat = torch.reshape(pts_flat,(-1,3))
        pts_flat = pts_flat.type(torch.float)
        pts_flat = torch.cat((self.avals * \
                              torch.sin(torch.matmul(pts_flat,
                                                     torch.transpose(self.bvals, 0, 1).float())), 
                              self.avals * \
                              torch.cos(torch.matmul(pts_flat,
                                                     torch.transpose(self.bvals, 0, 1).float()))), axis=-1)
        
        pts_flat = torch.reshape(pts_flat,(osize[2],osize[0],3*self.PEL*2))
        pts_flat = pts_flat.permute(1,2,0)        
        #pts_flat = np.concatenate([self.avals * np.sin(pts_flat @ self.bvals.T), 
        #                           self.avals * np.cos(pts_flat @ self.bvals.T)], axis=-1)
        net = self.conv_p(pts_flat.float())
        #---#///
        net = net + self.fc_cz_0(cz).unsqueeze(2)
        net = self.block0(net)
        net = net + self.fc_cz_1(cz).unsqueeze(2)
        net = self.block1(net)
        net = net + self.fc_cz_2(cz).unsqueeze(2)
        net = self.block2(net)
        net = net + self.fc_cz_3(cz).unsqueeze(2)
        net = self.block3(net)
        net = net + self.fc_cz_4(cz).unsqueeze(2)
        net = self.block4(net)
        net = net + self.fc_cz_5(cz).unsqueeze(2)
        net = self.block5(net)
        net = net + self.fc_cz_6(cz).unsqueeze(2)
        net = self.block6(net)

        out = self.conv_out(self.actvn(net))
        out = torch.sigmoid(out)
        #raise SystemExit('check')

        return out

# PE DECODER (INCLUDING RESNET SHORTCUTS) BUT EXCLUDING THE ADDITION OF CONDITIONING FEATURES
# Positional Encoding added to original DecoderEachLayerCLarger
# 21.02.18: using this to test if the addition of conditioning features is limiting the tests of over-fitting
# (Rationale: I'm pretty sure the conditioning image can shift across different viewpoints over the course of training)    
class DecoderPEnoC(nn.Module):
    def __init__(self, c_dim=128, z_dim=128, dim=3,
                 hidden_size=128, leaky=True, 
                 resnet_leaky=True, eq_lr=False):
        super().__init__()
        self.c_dim = c_dim
        self.eq_lr = eq_lr
        if not leaky:
            self.actvn = F.relu
        else:
            self.actvn = lambda x: F.leaky_relu(x, 0.2)
        
        if not resnet_leaky:
            self.resnet_actvn = F.relu
        else:
            self.resnet_actvn = lambda x: F.leaky_relu(x, 0.2)

        #!~!\\\
        self.PEL = 8
        inputLayer = dim*self.PEL*2
        self.max_posenc_log_scale =  8                
        bvals = 2.**np.arange(self.max_posenc_log_scale)
        bvals = np.reshape(np.eye(3)*bvals[:,None,None], [len(bvals)*3, 3])
        avals = np.ones((bvals.shape[0]))
        self.bvals = torch.from_numpy(bvals).cuda()
        self.avals = torch.from_numpy(avals).cuda()
            
        # Submodules
        self.conv_p = nn.Conv1d(inputLayer, hidden_size, 1)
        #---#///
        self.block0 = ResnetBlockPointwise(
            hidden_size, actvn=self.resnet_actvn, eq_lr=eq_lr)
        self.block1 = ResnetBlockPointwise(
            hidden_size, actvn=self.resnet_actvn, eq_lr=eq_lr)
        self.block2 = ResnetBlockPointwise(
            hidden_size, actvn=self.resnet_actvn, eq_lr=eq_lr)
        self.block3 = ResnetBlockPointwise(
            hidden_size, actvn=self.resnet_actvn, eq_lr=eq_lr)
        self.block4 = ResnetBlockPointwise(
            hidden_size, actvn=self.resnet_actvn, eq_lr=eq_lr)
        self.block5 = ResnetBlockPointwise(
            hidden_size, actvn=self.resnet_actvn, eq_lr=eq_lr)
        self.block6 = ResnetBlockPointwise(
            hidden_size, actvn=self.resnet_actvn, eq_lr=eq_lr)

        #self.fc_cz_0 = nn.Linear(c_dim + z_dim, hidden_size)
        #self.fc_cz_1 = nn.Linear(c_dim + z_dim, hidden_size)
        #self.fc_cz_2 = nn.Linear(c_dim + z_dim, hidden_size)
        #self.fc_cz_3 = nn.Linear(c_dim + z_dim, hidden_size)
        #self.fc_cz_4 = nn.Linear(c_dim + z_dim, hidden_size)
        #self.fc_cz_5 = nn.Linear(c_dim + z_dim, hidden_size)
        #self.fc_cz_6 = nn.Linear(c_dim + z_dim, hidden_size)

        self.conv_out = nn.Conv1d(hidden_size, 3, 1)

        if self.eq_lr:
            self.conv_p = EqualizedLR(self.conv_p)
            self.conv_out = EqualizedLR(self.conv_out)
            #self.fc_cz_0 = EqualizedLR(self.fc_cz_0)
            #self.fc_cz_1 = EqualizedLR(self.fc_cz_1)
            #self.fc_cz_2 = EqualizedLR(self.fc_cz_2)
            #self.fc_cz_3 = EqualizedLR(self.fc_cz_3)
            #self.fc_cz_4 = EqualizedLR(self.fc_cz_4)
            #self.fc_cz_5 = EqualizedLR(self.fc_cz_5)
            #self.fc_cz_6 = EqualizedLR(self.fc_cz_6)

        # Initialization
        nn.init.zeros_(self.conv_out.weight)

    def forward(self, p, geom_descr, z, **kwargs):
        c = geom_descr['global']
        batch_size, D, T = p.size()

        cz = torch.cat([c, z], dim=1)

        
        #!~!\\\
        osize = p.shape
        pts_flat = p.permute(2,0,1)
        pts_flat = torch.reshape(pts_flat,(-1,3))
        pts_flat = pts_flat.type(torch.float)
        pts_flat = torch.cat((self.avals * \
                              torch.sin(torch.matmul(pts_flat,
                                                     torch.transpose(self.bvals, 0, 1).float())), 
                              self.avals * \
                              torch.cos(torch.matmul(pts_flat,
                                                     torch.transpose(self.bvals, 0, 1).float()))), axis=-1)
        
        pts_flat = torch.reshape(pts_flat,(osize[2],osize[0],3*self.PEL*2))
        pts_flat = pts_flat.permute(1,2,0)        
        #pts_flat = np.concatenate([self.avals * np.sin(pts_flat @ self.bvals.T), 
        #                           self.avals * np.cos(pts_flat @ self.bvals.T)], axis=-1)
        net = self.conv_p(pts_flat.float())
        #---#///
        #net = net + self.fc_cz_0(cz).unsqueeze(2)
        net = self.block0(net)
        #net = net + self.fc_cz_1(cz).unsqueeze(2)
        net = self.block1(net)
        #net = net + self.fc_cz_2(cz).unsqueeze(2)
        net = self.block2(net)
        #net = net + self.fc_cz_3(cz).unsqueeze(2)
        net = self.block3(net)
        #net = net + self.fc_cz_4(cz).unsqueeze(2)
        net = self.block4(net)
        #net = net + self.fc_cz_5(cz).unsqueeze(2)
        net = self.block5(net)
        #net = net + self.fc_cz_6(cz).unsqueeze(2)
        net = self.block6(net)

        out = self.conv_out(self.actvn(net))
        out = torch.sigmoid(out)
        #raise SystemExit('check')

        return out
    
# SIREN DECODER (without conditioning, noC: 'no Conditioning')
# commented out in the forward step are a few approaches at normalizing the shape with -1 to 1 space
# currently set to enlarge truck example to -1 to 1 space
# (ie, allowing background points to go beyond -1 to 1 boundaries)
class DecoderSIRENnoC(nn.Module):
    def __init__(self, c_dim=128, z_dim=128, dim=3,
                 hidden_size=128, leaky=True, 
                 resnet_leaky=True, eq_lr=False):
        dim_in = dim
        dim_hidden = hidden_size
        dim_out = 3
        #change layers: 5 to 10 to 6
        num_layers = 6
        w0 = 30.
        w0_initial = 30.
        use_bias = True
        final_activation = None

        super().__init__()        
        self.layers = nn.ModuleList([])  

        #ADD LINEAR INPUT LAYER(s): (note, dropped the "is_first = ind == 0" line in the for loop)
        #self.first_layer1 = nn.Linear(dim, dim_hidden)
        #self.first_layer2 = nn.Linear(dim_hidden, dim_hidden)
        
        for ind in range(num_layers):
            #ADD LINEAR INPUT LAYER: (note, orig line is commented out below)
            is_first = ind == 0
            #is_first = False
            layer_w0 = w0_initial if is_first else w0
            layer_dim_in = dim_in if is_first else dim_hidden

            self.layers.append(Siren(
                dim_in = layer_dim_in,
                dim_out = dim_hidden,
                w0 = layer_w0,
                use_bias = use_bias,
                is_first = is_first
            ))

        #change last layer to nn.linear; orig is below:
        self.last_layer = Siren(dim_in = dim_hidden, dim_out = dim_out, w0 = w0, use_bias = use_bias, activation = final_activation)
        #self.last_layer = nn.Linear(dim_hidden, dim_out)

    def forward(self, p, geom_descr, z, **kwargs):
        #adjust input to range -1 to 1
        #n/r represent min / range for each respective dimension

        #if (torch.max(torch.abs(p))>1):
            #breakpoint()

        #PROPORTIONS FOR EACH PERSPECTIVE:
        #r = [2.464, 1.393, 1.466, 1.490, 1.497]
        #xn = [-0.771, -0.393, -0.443, -1.200, -0.406]
        #xr = [1.566, 1.393, 0.864, 1.490, 0.833]
        #yn = [-0.167, -0.124, -0.147, -0.165, -0.097]
        #yr = [1.089, 0.824, 0.947, 0.317, 1.497]
        #zn = [-1.358, -0.168, -0.166, -0.177, -0.181]
        #zr = [2.464, 0.349, 1.466, 0.342, 0.346]
        #r = [0.100, 0.057, 0.060, 0.061, 0.061]
        #xn = [-0.014, 0.001, -0.001, -0.032, 0.001]
        #xr = [0.064, 0.057, 0.035, 0.061, 0.034]
        #yn = [-0.031, -0.029, -0.030, -0.031, -0.028]
        #yr = [0.044, 0.034, 0.039, 0.013, 0.061]
        #zn = [-0.050, -0.002, -0.002, -0.002, -0.002]
        #zr = [0.100, 0.014, 0.060, 0.014, 0.014]
        #BELOW UPDATED TO SPECIFIC TRUCK SHAPE (ie, doesn't accomodate range of masked-out missing depths)
        #n=[-0.752, -0.647, -0.759, -0.435, -0.685]
        #x=[0.758, 0.519, 0.753, 0.292, 0.679]
        #n=[-0.710, -0.740, -0.712, -0.677, -0.098]
        #x=[0.620, 0.529, 0.620, 0.682, 0.171]
        #n=[-0.479, -0.691, -0.513, -0.682, -0.685]
        #x=[0.510, 0.696, 0.479, 0.677, 0.679]
        # = [1.510, 1.387, 1.513, 1.359, 1.364]
        #r = [1.510, 1.167, 1.513, 0.727, 1.364]
        #r = [1.329, 1.269, 1.332, 1.359, 0.270]
        #r = [0.988, 1.387, 0.991, 1.359, 1.364]

        #BELOW UPDATED TO ACCOMODATE MISSING DEPTHS/MASKED OUT PIXELS
        #xn=[-0.752, -0.647, -0.759, -1.200, -0.685]
        #xx=[0.758, 1.000, 0.753, 0.292, 0.679]
        #yn=[-0.710, -0.740, -0.712, -0.677, -0.098]
        #yx=[0.800, 0.700, 0.800, 0.682, 1.400]
        #zn=[-1.300, -0.691, -0.513, -0.682, -0.685]
        #zx=[0.510, 0.696, 1.300, 0.677, 0.679]
        #r = [1.810, 1.647, 1.813, 1.492, 1.498]
        #xr = [1.510, 1.647, 1.513, 1.492, 1.364]
        #yr = [1.510, 1.440, 1.512, 1.359, 1.498]
        #zr = [1.810, 1.387, 1.813, 1.359, 1.364]

        
        #ADD BUFFER:
        buffer = 1.01
        r = [i * buffer for i in r]
        
        #trouble updating arrays, used this to help address that
        og = p.clone().detach()                
        #breakpoint()
        #also, for debugging:
        #rec = p
        
        #TRANSFORMS:
        #scrap - another appoach to normalizing within -1,1 using mean and stddev
        #transform = Compose([Normalize(torch.Tensor(),
        
        #Maintain proportions - across all perspectives:
        R = max(r)
        
        XN = min(xn)
        XR = max(xx)-XN
        YN = min(yn)
        YR = max(yx)-YN
        ZN = min(zn)
        ZR = max(zx)-ZN
        XR = XR * buffer
        YR = YR * buffer
        ZR = ZR * buffer
        p[:, 0, :] = (((p[:, 0, :]-XN) + (((buffer-1)*XR)/2))/XR) * 2 - 1
        p[:, 1, :] = (((p[:, 1, :]-YN) + (((buffer-1)*YR)/2))/YR) * 2 - 1
        p[:, 2, :] = (((p[:, 2, :]-ZN) + (((buffer-1)*ZR)/2))/ZR) * 2 - 1
        
        #p[:, 0, :] = ((p[:, 0, :]-XN + ((R-XR)/2))/R) * 2 - 1
        #p[:, 1, :] = ((p[:, 1, :]-YN + ((R-YR)/2))/R) * 2 - 1
        #p[:, 2, :] = ((p[:, 2, :]-ZN + ((R-ZR)/2))/R) * 2 - 1
        
        
        #Maintain proportions - adjusted for each perspective:
        #for i in np.arange(p.shape[0]):            
            #p[i, 0, :] = ((p[i, 0, :]-xn[i] + ((r[i]-xr[i])/2))/r[i]) * 2 - 1
            #p[i, 1, :] = ((p[i, 1, :]-yn[i] + ((r[i]-yr[i])/2))/r[i]) * 2 - 1
            #p[i, 2, :] = ((p[i, 2, :]-zn[i] + ((r[i]-zr[i])/2))/r[i]) * 2 - 1
        
        #Distort proportions and focus on object, with 10% buffer added to each dimension:
        #p[0, 0, :] = ((p[0, 0, :]-xn + ((0.1*xr)/2))/(1.1*xr)) * 2 - 1
        #p[0, 1, :] = ((p[0, 1, :]-yn + ((0.1*yr)/2))/(1.1*yr)) * 2 - 1
        #p[0, 2, :] = ((p[0, 2, :]-zn + ((0.1*zr)/2))/(1.1*zr)) * 2 - 1  
        #Distort proportions, however not centered in range...
        #p[0, 0, :] = ((p[0, 0, :]-xn)/xr) * 2 - 1
        #p[0, 1, :] = ((p[0, 1, :]-yn)/yr) * 2 - 1
        #p[0, 2, :] = ((p[0, 2, :]-zn)/zr) * 2 - 1
        
        #if (torch.max(torch.abs(p))>1):
            #breakpoint()
            #print("  ~~~~~~~~  !!!!!!!!! OOOOO OOOOO BBBBB  !!!!!!!!!  ~~~~~~~~  ")
            #print(torch.min(p[0, 0, :]), torch.max(p[0, 0, :]))
            #print(torch.min(p[0, 1, :]), torch.max(p[0, 1, :]))
            #print(torch.min(p[0, 2, :]), torch.max(p[0, 2, :]))
            #print("//////////////////////////////////////////////////////////////")

        #if og.shape[0] == 5:
            #breakpoint()
        #for i in np.arange(og.shape[0]):
            #breakpoint()
            #print("@@@", i, torch.min(og[i, 0, :]).item(), torch.max(og[i, 0, :]).item(),
                 #torch.min(og[i, 1, :]).item(), torch.max(og[i, 1, :]).item(),
                 #torch.min(og[i, 2, :]).item(), torch.max(og[i, 2, :]).item(), sep=",")
                    
 
        #if (torch.max(torch.abs(p))>1):
            #breakpoint()        
        
        #x = torch.squeeze(p)
        x = p.permute(0, 2, 1)
        #print("@@@@ P, X, Xsq", p.shape, x.shape)
        #x = torch.transpose(x, 0, 1)
        #print(x.shape)
        gamma = None
        beta = None
        
        #rl = nn.ReLU()
        #ADD LINEAR INPUT LAYER:
        #x = self.first_layer1(x)        
        #ADD SIN ACTIVATION OF INPUT LAYER
        #x = rl(x)
        #ADD LINEAR INPUT LAYER:
        #x = self.first_layer2(x)        
        #ADD SIN ACTIVATION OF INPUT LAYER
        #x = torch.sin(x)
        
        #note, currently not implementing FiLM, therefore setting gamma and beta to none
        for layer in self.layers:
            x = layer(x, gamma, beta)
        out = self.last_layer(x)
        #out = torch.transpose(out, 0, 1)
        #out = torch.unsqueeze(out, 0)
        out = out.permute(0, 2, 1)
        return out
    
    
# SIREN DECODER WITH POSITIONAL ENCODING (no conditioning)   
class DecoderSIRENPEnoC(nn.Module):
    def __init__(self, c_dim=128, z_dim=128, dim=3,
                 hidden_size=128, leaky=True, 
                 resnet_leaky=True, eq_lr=False):
        super().__init__()

        
        #!~!\\\
        self.PEL = 8
        inputLayer = dim*self.PEL*2
        self.max_posenc_log_scale =  8                
        bvals = 2.**np.arange(self.max_posenc_log_scale)
        bvals = np.reshape(np.eye(3)*bvals[:,None,None], [len(bvals)*3, 3])
        avals = np.ones((bvals.shape[0]))
        self.bvals = torch.from_numpy(bvals).cuda()
        self.avals = torch.from_numpy(avals).cuda()

        
        dim_in = inputLayer
        dim_hidden = hidden_size
        dim_out = 3
        num_layers = 5
        w0 = 30.
        w0_initial = 30.
        use_bias = True
        final_activation = None

        self.layers = nn.ModuleList([])  

        for ind in range(num_layers):
            is_first = ind == 0
            layer_w0 = w0_initial if is_first else w0
            layer_dim_in = dim_in if is_first else dim_hidden

            self.layers.append(Siren(
                dim_in = layer_dim_in,
                dim_out = dim_hidden,
                w0 = layer_w0,
                use_bias = use_bias,
                is_first = is_first
            ))

        self.last_layer = Siren(dim_in = dim_hidden, dim_out = dim_out, w0 = w0, use_bias = use_bias, activation = final_activation)        

        self.conv_out = nn.Conv1d(hidden_size, 3, 1)

    def forward(self, p, geom_descr, z, **kwargs):
        
        #!~!\\\
        osize = p.shape
        pts_flat = p.permute(2,0,1)
        pts_flat = torch.reshape(pts_flat,(-1,3))
        pts_flat = pts_flat.type(torch.float)
        #checked to see if the difference in results is due to the Forier transformation
        #or simply having the additioal input layer that outputs to range -1 to 1
        #below is orig:
        pts_flat = torch.cat((self.avals * \
                              torch.sin(torch.matmul(pts_flat,
                                                     torch.transpose(self.bvals, 0, 1).float())), 
                              self.avals * \
                              torch.cos(torch.matmul(pts_flat,
                                                     torch.transpose(self.bvals, 0, 1).float()))), axis=-1)
        
        # "op-SIRENPE-1CAR-noCond-1-No3DcoordNormalization-NoPEsin"
        #pts_flat = torch.cat((self.avals * \
        #                      torch.matmul(pts_flat,
        #                                             torch.transpose(self.bvals, 0, 1).float()), 
        #                      self.avals * \
        #                      torch.matmul(pts_flat,
        #                                             torch.transpose(self.bvals, 0, 1).float())), axis=-1)
        
        pts_flat = torch.reshape(pts_flat,(osize[2],osize[0],3*self.PEL*2))
        pts_flat = pts_flat.permute(1,2,0)        
        #pts_flat = np.concatenate([self.avals * np.sin(pts_flat @ self.bvals.T), 
        #                           self.avals * np.cos(pts_flat @ self.bvals.T)], axis=-1)
        #nt = self.conv_p(pts_flat.float())
        #---#///
        #x = torch.squeeze(p)
        x = pts_flat.permute(0, 2, 1).float()
        #print("@@@@ P, X, Xsq", p.shape, x.shape)
        #x = torch.transpose(x, 0, 1)
        #print(x.shape)
        gamma = None
        beta = None
        #note, currently not implementing FiLM, therefore setting gamma and beta to none
        for layer in self.layers:
            x = layer(x, gamma, beta)
        out = self.last_layer(x)
        #out = torch.transpose(out, 0, 1)
        #out = torch.unsqueeze(out, 0)
        out = out.permute(0, 2, 1)
        return out

class DecoderEachLayerCLargerLOCALGEO(nn.Module):
    def __init__(self, c_dim=128, z_dim=128, dim=3,
                 hidden_size=128, leaky=True, 
                 resnet_leaky=True, eq_lr=False):
        super().__init__()
        self.c_dim = c_dim
        self.eq_lr = eq_lr
        if not leaky:
            self.actvn = F.relu
        else:
            self.actvn = lambda x: F.leaky_relu(x, 0.2)
        
        if not resnet_leaky:
            self.resnet_actvn = F.relu
        else:
            self.resnet_actvn = lambda x: F.leaky_relu(x, 0.2)

        # Submodules
        self.conv_p = nn.Conv1d(dim, hidden_size, 1)

        self.block0 = ResnetBlockPointwise(
            hidden_size, actvn=self.resnet_actvn, eq_lr=eq_lr)
        self.block1 = ResnetBlockPointwise(
            hidden_size, actvn=self.resnet_actvn, eq_lr=eq_lr)
        self.block2 = ResnetBlockPointwise(
            hidden_size, actvn=self.resnet_actvn, eq_lr=eq_lr)
        self.block3 = ResnetBlockPointwise(
            hidden_size, actvn=self.resnet_actvn, eq_lr=eq_lr)
        self.block4 = ResnetBlockPointwise(
            hidden_size, actvn=self.resnet_actvn, eq_lr=eq_lr)
        self.block5 = ResnetBlockPointwise(
            hidden_size, actvn=self.resnet_actvn, eq_lr=eq_lr)
        self.block6 = ResnetBlockPointwise(
            hidden_size, actvn=self.resnet_actvn, eq_lr=eq_lr)

        self.fc_cz_0 = nn.Linear(c_dim + z_dim, hidden_size)
        self.fc_cz_1 = nn.Linear(c_dim + z_dim, hidden_size)
        self.fc_cz_2 = nn.Linear(c_dim + z_dim, hidden_size)
        self.fc_cz_3 = nn.Linear(c_dim + z_dim, hidden_size)
        self.fc_cz_4 = nn.Linear(c_dim + z_dim, hidden_size)
        self.fc_cz_5 = nn.Linear(c_dim + z_dim, hidden_size)
        self.fc_cz_6 = nn.Linear(c_dim + z_dim, hidden_size)

        self.conv_out = nn.Conv1d(hidden_size, 3, 1)

        if self.eq_lr:
            self.conv_p = EqualizedLR(self.conv_p)
            self.conv_out = EqualizedLR(self.conv_out)
            self.fc_cz_0 = EqualizedLR(self.fc_cz_0)
            self.fc_cz_1 = EqualizedLR(self.fc_cz_1)
            self.fc_cz_2 = EqualizedLR(self.fc_cz_2)
            self.fc_cz_3 = EqualizedLR(self.fc_cz_3)
            self.fc_cz_4 = EqualizedLR(self.fc_cz_4)
            self.fc_cz_5 = EqualizedLR(self.fc_cz_5)
            self.fc_cz_6 = EqualizedLR(self.fc_cz_6)

        # Initialization
        nn.init.zeros_(self.conv_out.weight)

    def forward(self, p, geom_descr, z, loc3d_geom_descr=None):
        c = geom_descr['global'] # get local features as well
        local_c = geom_descr['local']
        batch_size, D, T = p.size()
        # print("loc3d_geom_descr: ", loc3d_geom_descr['local'].size())
        cz = torch.cat([c, z], dim=1) # concat local features
        net = self.conv_p(p)
        l_0 = self.fc_cz_0(cz).unsqueeze(2)
        # print("l_0: ", l_0.size(), net.size())
        net = net + l_0 + local_c
        net = self.block0(net)
        net = net + self.fc_cz_1(cz).unsqueeze(2) + local_c
        net = self.block1(net)
        net = net + self.fc_cz_2(cz).unsqueeze(2) + local_c
        net = self.block2(net)
        net = net + self.fc_cz_3(cz).unsqueeze(2) + local_c
        net = self.block3(net)
        net = net + self.fc_cz_4(cz).unsqueeze(2) + local_c
        net = self.block4(net)
        net = net + self.fc_cz_5(cz).unsqueeze(2) + local_c
        net = self.block5(net)
        net = net + self.fc_cz_6(cz).unsqueeze(2) + local_c
        net = self.block6(net)

        out = self.conv_out(self.actvn(net))
        out = torch.sigmoid(out)

        return out

    
# DecoderPE modified to incorporate local geometries, 
# in similar fashion as DecoderEachLayerCLargerLOCALGEO
class DecoderPELOCALGEO(nn.Module):
    def __init__(self, c_dim=128, z_dim=128, dim=3,
                 hidden_size=128, leaky=True, 
                 resnet_leaky=True, eq_lr=False):
        super().__init__()
        self.c_dim = c_dim
        self.eq_lr = eq_lr
        if not leaky:
            self.actvn = F.relu
        else:
            self.actvn = lambda x: F.leaky_relu(x, 0.2)
        
        if not resnet_leaky:
            self.resnet_actvn = F.relu
        else:
            self.resnet_actvn = lambda x: F.leaky_relu(x, 0.2)

        #!~!\\\
        self.PEL = 8
        inputLayer = dim*self.PEL*2
        self.max_posenc_log_scale =  8                
        bvals = 2.**np.arange(self.max_posenc_log_scale)
        bvals = np.reshape(np.eye(3)*bvals[:,None,None], [len(bvals)*3, 3])
        avals = np.ones((bvals.shape[0]))
        self.bvals = torch.from_numpy(bvals).cuda()
        self.avals = torch.from_numpy(avals).cuda()
            
        # Submodules
        self.conv_p = nn.Conv1d(inputLayer, hidden_size, 1)
        #---#///            

        self.block0 = ResnetBlockPointwise(
            hidden_size, actvn=self.resnet_actvn, eq_lr=eq_lr)
        self.block1 = ResnetBlockPointwise(
            hidden_size, actvn=self.resnet_actvn, eq_lr=eq_lr)
        self.block2 = ResnetBlockPointwise(
            hidden_size, actvn=self.resnet_actvn, eq_lr=eq_lr)
        self.block3 = ResnetBlockPointwise(
            hidden_size, actvn=self.resnet_actvn, eq_lr=eq_lr)
        self.block4 = ResnetBlockPointwise(
            hidden_size, actvn=self.resnet_actvn, eq_lr=eq_lr)
        self.block5 = ResnetBlockPointwise(
            hidden_size, actvn=self.resnet_actvn, eq_lr=eq_lr)
        self.block6 = ResnetBlockPointwise(
            hidden_size, actvn=self.resnet_actvn, eq_lr=eq_lr)

        self.fc_cz_0 = nn.Linear(c_dim + z_dim, hidden_size)
        self.fc_cz_1 = nn.Linear(c_dim + z_dim, hidden_size)
        self.fc_cz_2 = nn.Linear(c_dim + z_dim, hidden_size)
        self.fc_cz_3 = nn.Linear(c_dim + z_dim, hidden_size)
        self.fc_cz_4 = nn.Linear(c_dim + z_dim, hidden_size)
        self.fc_cz_5 = nn.Linear(c_dim + z_dim, hidden_size)
        self.fc_cz_6 = nn.Linear(c_dim + z_dim, hidden_size)

        self.conv_out = nn.Conv1d(hidden_size, 3, 1)

        if self.eq_lr:
            self.conv_p = EqualizedLR(self.conv_p)
            self.conv_out = EqualizedLR(self.conv_out)
            self.fc_cz_0 = EqualizedLR(self.fc_cz_0)
            self.fc_cz_1 = EqualizedLR(self.fc_cz_1)
            self.fc_cz_2 = EqualizedLR(self.fc_cz_2)
            self.fc_cz_3 = EqualizedLR(self.fc_cz_3)
            self.fc_cz_4 = EqualizedLR(self.fc_cz_4)
            self.fc_cz_5 = EqualizedLR(self.fc_cz_5)
            self.fc_cz_6 = EqualizedLR(self.fc_cz_6)

        # Initialization
        nn.init.zeros_(self.conv_out.weight)

    def forward(self, p, geom_descr, z, loc3d_geom_descr=None):
        c = geom_descr['global'] # get local features as well
        local_c = geom_descr['local']
        batch_size, D, T = p.size()
        #breakpoint()
        # print("loc3d_geom_descr: ", loc3d_geom_descr['local'].size())
        cz = torch.cat([c, z], dim=1) # concat local features
        
        
        #!~!\\\
        osize = p.shape
        pts_flat = p.permute(2,0,1)
        pts_flat = torch.reshape(pts_flat,(-1,3))
        pts_flat = pts_flat.type(torch.float)
        print(pts_flat.type, self.bvals.type)
        pts_flat = torch.cat((self.avals * \
                              torch.sin(torch.matmul(pts_flat,
                              torch.transpose(self.bvals, 0, 1).float())), 
                              self.avals * \
                              torch.cos(torch.matmul(pts_flat,
                              torch.transpose(self.bvals, 0, 1).float()))), axis=-1)
        
        pts_flat = torch.reshape(pts_flat,(osize[2],osize[0],3*self.PEL*2))
        pts_flat = pts_flat.permute(1,2,0)        
        #pts_flat = np.concatenate([self.avals * np.sin(pts_flat @ self.bvals.T), 
        #                           self.avals * np.cos(pts_flat @ self.bvals.T)], axis=-1)
        net = self.conv_p(pts_flat.float())
        #---#///
        
        l_0 = self.fc_cz_0(cz).unsqueeze(2)
        # print("l_0: ", l_0.size(), net.size())
        net = net + l_0 + local_c
        net = self.block0(net)
        net = net + self.fc_cz_1(cz).unsqueeze(2) + local_c
        net = self.block1(net)
        net = net + self.fc_cz_2(cz).unsqueeze(2) + local_c
        net = self.block2(net)
        net = net + self.fc_cz_3(cz).unsqueeze(2) + local_c
        net = self.block3(net)
        net = net + self.fc_cz_4(cz).unsqueeze(2) + local_c
        net = self.block4(net)
        net = net + self.fc_cz_5(cz).unsqueeze(2) + local_c
        net = self.block5(net)
        net = net + self.fc_cz_6(cz).unsqueeze(2) + local_c
        net = self.block6(net)

        out = self.conv_out(self.actvn(net))
        out = torch.sigmoid(out)

        return out