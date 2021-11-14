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
    def __init__(self, c_dim=128, z_dim=128, dim=7,
                 hidden_size=128, leaky=True, 
                 resnet_leaky=True, eq_lr=False):
        super().__init__()
        self.dim = dim
        self.c_dim = c_dim
        self.z_dim = z_dim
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

    def forward(self, p, nptr, nfmap, nemap, geom_descr, image_descr, **kwargs):

        batch_size, D, T = p.size()
        z = image_descr['global']
        if geom_descr != None:
            c = geom_descr['global']    
            if self.z_dim == 0:
                # did not use cond. encoder
                cz = c
            else:
                cz = torch.cat([c, z], dim=1) # concat global features
        else:
            cz = z

        ## New input
        if self.dim == 12:
            p = torch.cat([p, nptr, nfmap, nemap], dim=1)
        elif self.dim == 6:
            p = torch.cat([p, nptr], dim=1)
        elif self.dim == 7:
            nemap = (nemap[:,0,:] + nemap[:,1,:] + nemap[:,2,:]) / 3
            nemap = nemap[:,None,:]
            p = torch.cat([p, nptr, nemap], dim=1)

        p = p.type(torch.float)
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

        if self.dim == 3:
            out = self.conv_out(self.actvn(net))
            out = torch.sigmoid(out)

        # NEW
        if self.dim == 7:
            out = self.conv_out(net)
            out = torch.sigmoid(out)*2 - 1

        return out


class DecoderEachLayerCLargerLOCALGEO(nn.Module):
    def __init__(self, c_dim=128, z_dim=128, dim=3,
                 hidden_size=128, leaky=True,
                 resnet_leaky=True, eq_lr=False):
        super().__init__()
        self.c_dim = c_dim
        self.z_dim = z_dim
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

    def forward(self, p, nptr, nfmap, nemap, geom_descr, image_descr, **kwargs):
        c = geom_descr['global']
        local_c = geom_descr['local']
        z = image_descr['global']
        local_z = image_descr['local']
        if local_z == None:
            """
                This is called in two cases:
                    (1) the image encoder (resnet18) is used i.e 
                        when we don't have local features coming from DGCNN

                    (2) When we are using combined pointclouds, combined
                        local and global codes are stored in geom_descr i.e
                        c and local_c
            """
            local_z = torch.zeros_like(local_c)

        batch_size, D, T = p.size()

        if self.z_dim == 0:
            # did not use cond. encoder
            cz = c
        else:
            cz = torch.cat([c, z], dim=1)  # concat global features

        # Naive Feature Modulation
        local_code = local_z + local_c

        net = self.conv_p(p)
        net = net + self.fc_cz_0(cz).unsqueeze(2) + local_code
        net = self.block0(net)
        net = net + self.fc_cz_1(cz).unsqueeze(2) + local_code
        net = self.block1(net)
        net = net + self.fc_cz_2(cz).unsqueeze(2) + local_code
        net = self.block2(net)
        net = net + self.fc_cz_3(cz).unsqueeze(2) + local_code
        net = self.block3(net)
        net = net + self.fc_cz_4(cz).unsqueeze(2) + local_code
        net = self.block4(net)
        net = net + self.fc_cz_5(cz).unsqueeze(2) + local_code
        net = self.block5(net)
        net = net + self.fc_cz_6(cz).unsqueeze(2) + local_code
        net = self.block6(net)

        out = self.conv_out(self.actvn(net))
        out = torch.sigmoid(out)

        return out


class DecoderEachLayerCLargerLOCALGEO_FiLM(nn.Module):
    def __init__(self, c_dim=128, z_dim=128, dim=3,
                 hidden_size=128, leaky=True, 
                 resnet_leaky=True, eq_lr=False):
        super().__init__()
        self.c_dim = c_dim
        self.z_dim = z_dim
        self.eq_lr = eq_lr
        self.hidden_size = hidden_size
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

        self.fc_cz_0 = nn.Sequential(
            nn.Linear(512 + 128, hidden_size*2),
            nn.ReLU(),
            nn.Linear(hidden_size * 2, hidden_size * 2)
        )

        self.fc_cz_1 = nn.Sequential(
            nn.Linear(512 + 128, hidden_size*2),
            nn.ReLU(),
            nn.Linear(hidden_size * 2, hidden_size * 2)
        )

        self.fc_cz_2 = nn.Sequential(
            nn.Linear(512 + 128, hidden_size*2),
            nn.ReLU(),
            nn.Linear(hidden_size * 2, hidden_size * 2)
        )

        self.fc_cz_3 = nn.Sequential(
            nn.Linear(512 + 128, hidden_size*2),
            nn.ReLU(),
            nn.Linear(hidden_size * 2, hidden_size * 2)
        )

        self.fc_cz_4 = nn.Sequential(
            nn.Linear(512 + 128, hidden_size*2),
            nn.ReLU(),
            nn.Linear(hidden_size * 2, hidden_size * 2)
        )

        self.fc_cz_5 = nn.Sequential(
            nn.Linear(512 + 128, hidden_size*2),
            nn.ReLU(),
            nn.Linear(hidden_size * 2, hidden_size * 2)
        )

        self.fc_cz_6 = nn.Sequential(
            nn.Linear(512 + 128, hidden_size*2),
            nn.ReLU(),
            nn.Linear(hidden_size * 2, hidden_size * 2)
        )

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

    def forward(self, p, geom_descr, image_descr):
        c = geom_descr['global']
        local_c = geom_descr['local']
        z = image_descr['global']
        local_z = image_descr['local']
        if local_z == None:
            """
                This is called in two cases:
                    (1) the image encoder (resnet18) is used i.e 
                        when we don't have local features coming from DGCNN

                    (2) When we are using combined pointclouds, combined
                        local and global codes are stored in geom_descr i.e
                        c and local_c
            """
            local_z = torch.zeros_like(local_c)

        batch_size, D, T = p.size()

        if self.z_dim == 0:
            # did not use cond. encoder
            cz = c
        else:
            cz = torch.cat([c, z], dim=1) # concat global features

        # Naive Feature Modulation
        local_code = local_z + local_c

        #!!!!! DEBUG !!!!!
        #import pdb
        #pdb.set_trace()

        #expand global encoding to sample size for each batch
        #concat with local encoding
        #transform encoding to batch*samples, inputfeatures
        cz = cz.unsqueeze(2).repeat(1, 1, local_code.shape[2])
        encoding = torch.cat([local_code, cz], dim=1)
        encoding = encoding.permute(0, 2, 1)
        encdim = encoding.shape
        encoding = torch.reshape(encoding, (encdim[0]*encdim[1], encdim[2]))


        #calculate gammas and betas for each resnet block
        # transform back to dimensions batch, features, samplesize
        film0 = torch.reshape(self.fc_cz_0(encoding), (encdim[0], encdim[1], self.hidden_size*2))
        gamma0, beta0 = torch.split(film0, self.hidden_size, dim=2)
        gamma0 = gamma0.permute(0, 2, 1)
        beta0 = beta0.permute(0, 2, 1)

        film1 = torch.reshape(self.fc_cz_1(encoding), (encdim[0], encdim[1], self.hidden_size*2))
        gamma1, beta1 = torch.split(film1, self.hidden_size, dim=2)
        gamma1 = gamma1.permute(0, 2, 1)
        beta1 = beta1.permute(0, 2, 1)

        film2 = torch.reshape(self.fc_cz_2(encoding), (encdim[0], encdim[1], self.hidden_size*2))
        gamma2, beta2 = torch.split(film2, self.hidden_size, dim=2)
        gamma2 = gamma2.permute(0, 2, 1)
        beta2 = beta2.permute(0, 2, 1)

        film3 = torch.reshape(self.fc_cz_3(encoding), (encdim[0], encdim[1], self.hidden_size*2))
        gamma3, beta3 = torch.split(film3, self.hidden_size, dim=2)
        gamma3 = gamma3.permute(0, 2, 1)
        beta3 = beta3.permute(0, 2, 1)

        film4 = torch.reshape(self.fc_cz_4(encoding), (encdim[0], encdim[1], self.hidden_size*2))
        gamma4, beta4 = torch.split(film4, self.hidden_size, dim=2)
        gamma4 = gamma4.permute(0, 2, 1)
        beta4 = beta4.permute(0, 2, 1)

        film5 = torch.reshape(self.fc_cz_5(encoding), (encdim[0], encdim[1], self.hidden_size*2))
        gamma5, beta5 = torch.split(film5, self.hidden_size, dim=2)
        gamma5 = gamma5.permute(0, 2, 1)
        beta5 = beta5.permute(0, 2, 1)

        film6 = torch.reshape(self.fc_cz_6(encoding), (encdim[0], encdim[1], self.hidden_size*2))
        gamma6, beta6 = torch.split(film6, self.hidden_size, dim=2)
        gamma6 = gamma6.permute(0, 2, 1)
        beta6 = beta6.permute(0, 2, 1)


        net = self.conv_p(p)
        net = net*gamma0 + beta0

        net = self.block0(net)
        net = net*gamma1 + beta1
        net = self.block1(net)
        net = net*gamma2 + beta2
        net = self.block2(net)
        net = net*gamma3 + beta3
        net = self.block3(net)
        net = net*gamma4 + beta4
        net = self.block4(net)
        net = net*gamma5 + beta5
        net = self.block5(net)
        net = net*gamma6 + beta6
        net = self.block6(net)

        out = self.conv_out(self.actvn(net))
        out = torch.sigmoid(out)

        return out


# Positional Encoding added to original DecoderEachLayerCLarger
class DecoderPE(nn.Module):
    def __init__(self, c_dim=128, z_dim=128, dim=7,
                 hidden_size=128, leaky=True, 
                 resnet_leaky=True, eq_lr=False):
        super().__init__()
        self.c_dim = c_dim
        self.z_dim = z_dim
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
        self.dim = dim
        self.PEL = 8
        inputLayer = self.dim*self.PEL*2
        self.max_posenc_log_scale =  8                
        bvals = 2.**np.arange(self.max_posenc_log_scale)
        bvals = np.reshape(np.eye(self.dim)*bvals[:,None,None], [len(bvals)*self.dim, self.dim])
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

    def forward(self, p, nptr, nfmap, nemap, geom_descr, image_descr, **kwargs):
        c = geom_descr['global']
        z = image_descr['global']

        batch_size, D, T = p.size()

        if self.z_dim == 0:
            # did not use cond. encoder
            cz = c
        else:
            cz = torch.cat([c, z], dim=1) # concat global features

        ## New input
        if self.dim == 12:
            p = torch.cat([p, nptr, nfmap, nemap], dim=1)
        elif self.dim == 6:
            p = torch.cat([p, nptr], dim=1)
        elif self.dim == 7:
            nemap = (nemap[:,0,:] + nemap[:,1,:] + nemap[:,2,:]) / 3
            nemap = nemap[:,None,:]
            p = torch.cat([p, nptr, nemap], dim=1)

        osize = p.shape
        pts_flat = p.permute(2,0,1)
        pts_flat = torch.reshape(pts_flat,(-1,self.dim))
        pts_flat = pts_flat.type(torch.float)
        pts_flat = torch.cat((self.avals * \
                              torch.sin(torch.matmul(pts_flat,
                                                     torch.transpose(self.bvals, 0, 1).float())),
                              self.avals * \
                              torch.cos(torch.matmul(pts_flat,
                                                     torch.transpose(self.bvals, 0, 1).float()))), axis=-1)

        pts_flat = torch.reshape(pts_flat,(osize[2],osize[0],self.dim*self.PEL*2))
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

        out = self.conv_out(net)
        # out = self.conv_out(self.actvn(net))
        # modified sigmoid
        # out = torch.sigmoid(out)*2 - 1
        out = torch.clamp(out, min=-1, max=1)

        return out
    
# DecoderPE modified to incorporate local geometries, 
# in similar fashion as DecoderEachLayerCLargerLOCALGEO
class DecoderPELOCALGEO(nn.Module):
    def __init__(self, c_dim=128, z_dim=128, dim=3,
                 hidden_size=128, leaky=True, 
                 resnet_leaky=True, eq_lr=False):
        super().__init__()
        self.c_dim = c_dim
        self.z_dim = z_dim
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

    def forward(self, p, geom_descr, image_descr):
        c = geom_descr['global']
        local_c = geom_descr['local']
        z = image_descr['global']
        local_z = image_descr['local']
        if local_z == None:
            """
                This is called in two cases:
                    (1) the image encoder (resnet18) is used i.e 
                        when we don't have local features coming from DGCNN

                    (2) When we are using combined pointclouds, combined
                        local and global codes are stored in geom_descr i.e
                        c and local_c
            """
            local_z = torch.zeros_like(local_c)

        batch_size, D, T = p.size()

        if self.z_dim == 0:
            # did not use cond. encoder
            cz = c
        else:
            cz = torch.cat([c, z], dim=1) # concat global features        
        
        #!~!\\\
        osize = p.shape
        pts_flat = p.permute(2,0,1)
        pts_flat = torch.reshape(pts_flat,(-1,3))
        pts_flat = pts_flat.type(torch.float)
        pts_flat = torch.cat((self.avals * \
                              torch.sin(torch.matmul(pts_flat,
                              torch.transpose(self.bvals, 0, 1).float())).double(),
                              self.avals * \
                              torch.cos(torch.matmul(pts_flat,
                              torch.transpose(self.bvals, 0, 1).float())).double()), dim=-1)
        
        pts_flat = torch.reshape(pts_flat,(osize[2],osize[0],3*self.PEL*2))
        pts_flat = pts_flat.permute(1,2,0)        
        #pts_flat = np.concatenate([self.avals * np.sin(pts_flat @ self.bvals.T), 
        #                           self.avals * np.cos(pts_flat @ self.bvals.T)], axis=-1)
        net = self.conv_p(pts_flat.float())
        #---#///

        net = net + self.fc_cz_0(cz).unsqueeze(2) + local_c + local_z
        net = self.block0(net)
        net = net + self.fc_cz_1(cz).unsqueeze(2) + local_c + local_z
        net = self.block1(net)
        net = net + self.fc_cz_2(cz).unsqueeze(2) + local_c + local_z
        net = self.block2(net)
        net = net + self.fc_cz_3(cz).unsqueeze(2) + local_c + local_z
        net = self.block3(net)
        net = net + self.fc_cz_4(cz).unsqueeze(2) + local_c + local_z
        net = self.block4(net)
        net = net + self.fc_cz_5(cz).unsqueeze(2) + local_c + local_z
        net = self.block5(net)
        net = net + self.fc_cz_6(cz).unsqueeze(2) + local_c + local_z
        net = self.block6(net)

        out = self.conv_out(self.actvn(net))
        out = torch.sigmoid(out)

        return out


# DecoderPE + local geometries + film,
class DecoderPELOCALGEO_FiLM(nn.Module):
    def __init__(self, c_dim=128, z_dim=128, dim=3,
                 hidden_size=128, leaky=True,
                 resnet_leaky=True, eq_lr=False):
        super().__init__()
        self.c_dim = c_dim
        self.z_dim = z_dim
        self.eq_lr = eq_lr
        self.hidden_size = hidden_size
        if not leaky:
            self.actvn = F.relu
        else:
            self.actvn = lambda x: F.leaky_relu(x, 0.2)

        if not resnet_leaky:
            self.resnet_actvn = F.relu
        else:
            self.resnet_actvn = lambda x: F.leaky_relu(x, 0.2)

        # !~!\\\
        self.PEL = 8
        inputLayer = dim * self.PEL * 2
        self.max_posenc_log_scale = 8
        bvals = 2. ** np.arange(self.max_posenc_log_scale)
        bvals = np.reshape(np.eye(3) * bvals[:, None, None], [len(bvals) * 3, 3])
        avals = np.ones((bvals.shape[0]))
        self.bvals = torch.from_numpy(bvals).cuda()
        self.avals = torch.from_numpy(avals).cuda()

        # Submodules
        self.conv_p = nn.Conv1d(inputLayer, hidden_size, 1)
        # ---#///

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


        self.fc_cz_0 = nn.Sequential(
            nn.Linear(512 + 128, hidden_size*2),
            nn.ReLU(),
            nn.Linear(hidden_size * 2, hidden_size * 2)
        )

        self.fc_cz_1 = nn.Sequential(
            nn.Linear(512 + 128, hidden_size*2),
            nn.ReLU(),
            nn.Linear(hidden_size * 2, hidden_size * 2)
        )

        self.fc_cz_2 = nn.Sequential(
            nn.Linear(512 + 128, hidden_size*2),
            nn.ReLU(),
            nn.Linear(hidden_size * 2, hidden_size * 2)
        )

        self.fc_cz_3 = nn.Sequential(
            nn.Linear(512 + 128, hidden_size*2),
            nn.ReLU(),
            nn.Linear(hidden_size * 2, hidden_size * 2)
        )

        self.fc_cz_4 = nn.Sequential(
            nn.Linear(512 + 128, hidden_size*2),
            nn.ReLU(),
            nn.Linear(hidden_size * 2, hidden_size * 2)
        )

        self.fc_cz_5 = nn.Sequential(
            nn.Linear(512 + 128, hidden_size*2),
            nn.ReLU(),
            nn.Linear(hidden_size * 2, hidden_size * 2)
        )

        self.fc_cz_6 = nn.Sequential(
            nn.Linear(512 + 128, hidden_size*2),
            nn.ReLU(),
            nn.Linear(hidden_size * 2, hidden_size * 2)
        )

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

    def forward(self, p, geom_descr, image_descr):
        c = geom_descr['global']
        local_c = geom_descr['local']
        z = image_descr['global']
        local_z = image_descr['local']
        if local_z == None:
            """
                This is called in two cases:
                    (1) the image encoder (resnet18) is used i.e 
                        when we don't have local features coming from DGCNN

                    (2) When we are using combined pointclouds, combined
                        local and global codes are stored in geom_descr i.e
                        c and local_c
            """
            local_z = torch.zeros_like(local_c)

        batch_size, D, T = p.size()

        if self.z_dim == 0:
            # did not use cond. encoder
            cz = c
        else:
            cz = torch.cat([c, z], dim=1)  # concat global features


        # Naive Feature Modulation
        local_code = local_z + local_c

        #!!!!! DEBUG !!!!!
        #import pdb
        #pdb.set_trace()

        #expand global encoding to sample size for each batch
        #concat with local encoding
        #transform encoding to batch*samples, inputfeatures
        cz = cz.unsqueeze(2).repeat(1, 1, local_code.shape[2])
        encoding = torch.cat([local_code, cz], dim=1)
        encoding = encoding.permute(0, 2, 1)
        encdim = encoding.shape
        encoding = torch.reshape(encoding, (encdim[0]*encdim[1], encdim[2]))


        #calculate gammas and betas for each resnet block
        # transform back to dimensions batch, features, samplesize
        film0 = torch.reshape(self.fc_cz_0(encoding), (encdim[0], encdim[1], self.hidden_size*2))
        gamma0, beta0 = torch.split(film0, self.hidden_size, dim=2)
        gamma0 = gamma0.permute(0, 2, 1)
        beta0 = beta0.permute(0, 2, 1)

        film1 = torch.reshape(self.fc_cz_1(encoding), (encdim[0], encdim[1], self.hidden_size*2))
        gamma1, beta1 = torch.split(film1, self.hidden_size, dim=2)
        gamma1 = gamma1.permute(0, 2, 1)
        beta1 = beta1.permute(0, 2, 1)

        film2 = torch.reshape(self.fc_cz_2(encoding), (encdim[0], encdim[1], self.hidden_size*2))
        gamma2, beta2 = torch.split(film2, self.hidden_size, dim=2)
        gamma2 = gamma2.permute(0, 2, 1)
        beta2 = beta2.permute(0, 2, 1)

        film3 = torch.reshape(self.fc_cz_3(encoding), (encdim[0], encdim[1], self.hidden_size*2))
        gamma3, beta3 = torch.split(film3, self.hidden_size, dim=2)
        gamma3 = gamma3.permute(0, 2, 1)
        beta3 = beta3.permute(0, 2, 1)

        film4 = torch.reshape(self.fc_cz_4(encoding), (encdim[0], encdim[1], self.hidden_size*2))
        gamma4, beta4 = torch.split(film4, self.hidden_size, dim=2)
        gamma4 = gamma4.permute(0, 2, 1)
        beta4 = beta4.permute(0, 2, 1)

        film5 = torch.reshape(self.fc_cz_5(encoding), (encdim[0], encdim[1], self.hidden_size*2))
        gamma5, beta5 = torch.split(film5, self.hidden_size, dim=2)
        gamma5 = gamma5.permute(0, 2, 1)
        beta5 = beta5.permute(0, 2, 1)

        film6 = torch.reshape(self.fc_cz_6(encoding), (encdim[0], encdim[1], self.hidden_size*2))
        gamma6, beta6 = torch.split(film6, self.hidden_size, dim=2)
        gamma6 = gamma6.permute(0, 2, 1)
        beta6 = beta6.permute(0, 2, 1)

        # !~!\\\
        osize = p.shape
        pts_flat = p.permute(2, 0, 1)
        pts_flat = torch.reshape(pts_flat, (-1, 3))
        pts_flat = pts_flat.type(torch.float)
        pts_flat = torch.cat((self.avals * \
                              torch.sin(torch.matmul(pts_flat,
                                                     torch.transpose(self.bvals, 0, 1).float())).double(),
                              self.avals * \
                              torch.cos(torch.matmul(pts_flat,
                                                     torch.transpose(self.bvals, 0, 1).float())).double()), dim=-1)

        pts_flat = torch.reshape(pts_flat, (osize[2], osize[0], 3 * self.PEL * 2))
        pts_flat = pts_flat.permute(1, 2, 0)
        # pts_flat = np.concatenate([self.avals * np.sin(pts_flat @ self.bvals.T),
        #                           self.avals * np.cos(pts_flat @ self.bvals.T)], axis=-1)
        net = self.conv_p(pts_flat.float())
        # ---#///

        net = net*gamma0 + beta0

        net = self.block0(net)
        net = net*gamma1 + beta1
        net = self.block1(net)
        net = net*gamma2 + beta2
        net = self.block2(net)
        net = net*gamma3 + beta3
        net = self.block3(net)
        net = net*gamma4 + beta4
        net = self.block4(net)
        net = net*gamma5 + beta5
        net = self.block5(net)
        net = net*gamma6 + beta6
        net = self.block6(net)

        out = self.conv_out(self.actvn(net))
        out = torch.sigmoid(out)

        return out




# DecoderPE + local geometries + film,
class DecoderPELOCALGEO_FiLMseq(nn.Module):
    def __init__(self, c_dim=128, z_dim=128, dim=3,
                 hidden_size=128, leaky=True,
                 resnet_leaky=True, eq_lr=False):
        super().__init__()
        self.c_dim = c_dim
        self.z_dim = z_dim
        self.eq_lr = eq_lr
        self.hidden_size = hidden_size
        if not leaky:
            self.actvn = F.relu
        else:
            self.actvn = lambda x: F.leaky_relu(x, 0.2)

        if not resnet_leaky:
            self.resnet_actvn = F.relu
        else:
            self.resnet_actvn = lambda x: F.leaky_relu(x, 0.2)

        # !~!\\\
        self.PEL = 8
        inputLayer = dim * self.PEL * 2
        self.max_posenc_log_scale = 8
        bvals = 2. ** np.arange(self.max_posenc_log_scale)
        bvals = np.reshape(np.eye(3) * bvals[:, None, None], [len(bvals) * 3, 3])
        avals = np.ones((bvals.shape[0]))
        self.bvals = torch.from_numpy(bvals).cuda()
        self.avals = torch.from_numpy(avals).cuda()

        # Submodules
        self.conv_p = nn.Conv1d(inputLayer, hidden_size, 1)
        # ---#///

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


        self.fc_cz_0 = nn.Sequential(
            nn.Linear(512 + 128, hidden_size*2),
            nn.ReLU(),
            nn.Linear(hidden_size * 2, hidden_size * 2)
        )

        self.fc_cz_1 = nn.Sequential(
            nn.Linear(hidden_size*2, hidden_size*2),
            nn.ReLU(),
            nn.Linear(hidden_size * 2, hidden_size * 2)
        )

        self.fc_cz_2 = nn.Sequential(
            nn.Linear(hidden_size*2, hidden_size*2),
            nn.ReLU(),
            nn.Linear(hidden_size * 2, hidden_size * 2)
        )

        self.fc_cz_3 = nn.Sequential(
            nn.Linear(hidden_size*2, hidden_size*2),
            nn.ReLU(),
            nn.Linear(hidden_size * 2, hidden_size * 2)
        )

        self.fc_cz_4 = nn.Sequential(
            nn.Linear(hidden_size*2, hidden_size*2),
            nn.ReLU(),
            nn.Linear(hidden_size * 2, hidden_size * 2)
        )

        self.fc_cz_5 = nn.Sequential(
            nn.Linear(hidden_size*2, hidden_size*2),
            nn.ReLU(),
            nn.Linear(hidden_size * 2, hidden_size * 2)
        )

        self.fc_cz_6 = nn.Sequential(
            nn.Linear(hidden_size*2, hidden_size*2),
            nn.ReLU(),
            nn.Linear(hidden_size * 2, hidden_size * 2)
        )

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

    def forward(self, p, geom_descr, image_descr):
        c = geom_descr['global']
        local_c = geom_descr['local']
        z = image_descr['global']
        local_z = image_descr['local']
        if local_z == None:
            """
                This is called in two cases:
                    (1) the image encoder (resnet18) is used i.e 
                        when we don't have local features coming from DGCNN

                    (2) When we are using combined pointclouds, combined
                        local and global codes are stored in geom_descr i.e
                        c and local_c
            """
            local_z = torch.zeros_like(local_c)

        batch_size, D, T = p.size()

        if self.z_dim == 0:
            # did not use cond. encoder
            cz = c
        else:
            cz = torch.cat([c, z], dim=1)  # concat global features


        # Naive Feature Modulation
        local_code = local_z + local_c

        #!!!!! DEBUG !!!!!
        #import pdb
        #pdb.set_trace()

        #expand global encoding to sample size for each batch
        #concat with local encoding
        #transform encoding to batch*samples, inputfeatures
        cz = cz.unsqueeze(2).repeat(1, 1, local_code.shape[2])
        encoding = torch.cat([local_code, cz], dim=1)
        encoding = encoding.permute(0, 2, 1)
        encdim = encoding.shape
        encoding = torch.reshape(encoding, (encdim[0]*encdim[1], encdim[2]))


        #calculate gammas and betas for each resnet block
        # transform back to dimensions batch, features, samplesize
        film0 = torch.reshape(self.fc_cz_0(encoding), (encdim[0], encdim[1], self.hidden_size*2))
        gamma0, beta0 = torch.split(film0, self.hidden_size, dim=2)
        gamma0 = gamma0.permute(0, 2, 1)
        beta0 = beta0.permute(0, 2, 1)

        film1 = torch.reshape(self.fc_cz_1(film0), (encdim[0], encdim[1], self.hidden_size*2))
        gamma1, beta1 = torch.split(film1, self.hidden_size, dim=2)
        gamma1 = gamma1.permute(0, 2, 1)
        beta1 = beta1.permute(0, 2, 1)

        film2 = torch.reshape(self.fc_cz_2(film1), (encdim[0], encdim[1], self.hidden_size*2))
        gamma2, beta2 = torch.split(film2, self.hidden_size, dim=2)
        gamma2 = gamma2.permute(0, 2, 1)
        beta2 = beta2.permute(0, 2, 1)

        film3 = torch.reshape(self.fc_cz_3(film2), (encdim[0], encdim[1], self.hidden_size*2))
        gamma3, beta3 = torch.split(film3, self.hidden_size, dim=2)
        gamma3 = gamma3.permute(0, 2, 1)
        beta3 = beta3.permute(0, 2, 1)

        film4 = torch.reshape(self.fc_cz_4(film3), (encdim[0], encdim[1], self.hidden_size*2))
        gamma4, beta4 = torch.split(film4, self.hidden_size, dim=2)
        gamma4 = gamma4.permute(0, 2, 1)
        beta4 = beta4.permute(0, 2, 1)

        film5 = torch.reshape(self.fc_cz_5(film4), (encdim[0], encdim[1], self.hidden_size*2))
        gamma5, beta5 = torch.split(film5, self.hidden_size, dim=2)
        gamma5 = gamma5.permute(0, 2, 1)
        beta5 = beta5.permute(0, 2, 1)

        film6 = torch.reshape(self.fc_cz_6(film5), (encdim[0], encdim[1], self.hidden_size*2))
        gamma6, beta6 = torch.split(film6, self.hidden_size, dim=2)
        gamma6 = gamma6.permute(0, 2, 1)
        beta6 = beta6.permute(0, 2, 1)

        # !~!\\\
        osize = p.shape
        pts_flat = p.permute(2, 0, 1)
        pts_flat = torch.reshape(pts_flat, (-1, 3))
        pts_flat = pts_flat.type(torch.float)
        pts_flat = torch.cat((self.avals * \
                              torch.sin(torch.matmul(pts_flat,
                                                     torch.transpose(self.bvals, 0, 1).float())).double(),
                              self.avals * \
                              torch.cos(torch.matmul(pts_flat,
                                                     torch.transpose(self.bvals, 0, 1).float())).double()), dim=-1)

        pts_flat = torch.reshape(pts_flat, (osize[2], osize[0], 3 * self.PEL * 2))
        pts_flat = pts_flat.permute(1, 2, 0)
        # pts_flat = np.concatenate([self.avals * np.sin(pts_flat @ self.bvals.T),
        #                           self.avals * np.cos(pts_flat @ self.bvals.T)], axis=-1)
        net = self.conv_p(pts_flat.float())
        # ---#///

        net = net*gamma0 + beta0

        net = self.block0(net)
        net = net*gamma1 + beta1
        net = self.block1(net)
        net = net*gamma2 + beta2
        net = self.block2(net)
        net = net*gamma3 + beta3
        net = self.block3(net)
        net = net*gamma4 + beta4
        net = self.block4(net)
        net = net*gamma5 + beta5
        net = self.block5(net)
        net = net*gamma6 + beta6
        net = self.block6(net)

        out = self.conv_out(self.actvn(net))
        out = torch.sigmoid(out)

        return out


# DecoderPE + local geometries + film + batchnorm,
class DecoderPELOCALGEO_FiLM_BN(nn.Module):
    def __init__(self, c_dim=128, z_dim=128, dim=3,
                 hidden_size=128, leaky=True,
                 resnet_leaky=True, eq_lr=False):
        super().__init__()
        self.c_dim = c_dim
        self.z_dim = z_dim
        self.eq_lr = eq_lr
        self.hidden_size = hidden_size
        if not leaky:
            self.actvn = F.relu
        else:
            self.actvn = lambda x: F.leaky_relu(x, 0.2)

        if not resnet_leaky:
            self.resnet_actvn = F.relu
        else:
            self.resnet_actvn = lambda x: F.leaky_relu(x, 0.2)

        # !~!\\\
        self.PEL = 8
        inputLayer = dim * self.PEL * 2
        self.max_posenc_log_scale = 8
        bvals = 2. ** np.arange(self.max_posenc_log_scale)
        bvals = np.reshape(np.eye(3) * bvals[:, None, None], [len(bvals) * 3, 3])
        avals = np.ones((bvals.shape[0]))
        self.bvals = torch.from_numpy(bvals).cuda()
        self.avals = torch.from_numpy(avals).cuda()

        # Submodules
        self.conv_p = nn.Conv1d(inputLayer, hidden_size, 1)
        # ---#///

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


        self.fc_cz_0 = nn.Sequential(
            nn.Linear(self.c_dim, hidden_size*2),
            nn.ReLU(),
            nn.Linear(hidden_size * 2, hidden_size * 2)
        )

        self.fc_cz_1 = nn.Sequential(
            nn.Linear(self.c_dim, hidden_size*2),
            nn.ReLU(),
            nn.Linear(hidden_size * 2, hidden_size * 2)
        )

        self.fc_cz_2 = nn.Sequential(
            nn.Linear(self.c_dim, hidden_size*2),
            nn.ReLU(),
            nn.Linear(hidden_size * 2, hidden_size * 2)
        )

        self.fc_cz_3 = nn.Sequential(
            nn.Linear(self.c_dim, hidden_size*2),
            nn.ReLU(),
            nn.Linear(hidden_size * 2, hidden_size * 2)
        )

        self.fc_cz_4 = nn.Sequential(
            nn.Linear(self.c_dim, hidden_size*2),
            nn.ReLU(),
            nn.Linear(hidden_size * 2, hidden_size * 2)
        )

        self.fc_cz_5 = nn.Sequential(
            nn.Linear(self.c_dim, hidden_size*2),
            nn.ReLU(),
            nn.Linear(hidden_size * 2, hidden_size * 2)
        )

        self.fc_cz_6 = nn.Sequential(
            nn.Linear(self.c_dim, hidden_size*2),
            nn.ReLU(),
            nn.Linear(hidden_size * 2, hidden_size * 2)
        )

        self.bn0 = nn.BatchNorm1d(self.hidden_size, affine=False)
        self.bn1 = nn.BatchNorm1d(self.hidden_size, affine=False)
        self.bn2 = nn.BatchNorm1d(self.hidden_size, affine=False)
        self.bn3 = nn.BatchNorm1d(self.hidden_size, affine=False)
        self.bn4 = nn.BatchNorm1d(self.hidden_size, affine=False)
        self.bn5 = nn.BatchNorm1d(self.hidden_size, affine=False)
        self.bn6 = nn.BatchNorm1d(self.hidden_size, affine=False)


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

    def forward(self, p, geom_descr, image_descr):
        c = geom_descr['global']
        local_c = geom_descr['local']
        z = image_descr['global']
        local_z = image_descr['local']
        if local_z == None:
            """
                This is called in two cases:
                    (1) the image encoder (resnet18) is used i.e 
                        when we don't have local features coming from DGCNN

                    (2) When we are using combined pointclouds, combined
                        local and global codes are stored in geom_descr i.e
                        c and local_c
            """
            local_z = torch.zeros_like(local_c)

        batch_size, D, T = p.size()

        # import pdb
        # pdb.set_trace()
        if self.z_dim == 0:
            # did not use cond. encoder
            cz = c
        else:
            cz = torch.cat([c, z], dim=1)  # concat global features


        # Naive Feature Modulation
        local_code = local_z + local_c

        #!!!!! DEBUG !!!!!
        #import pdb
        #pdb.set_trace()

        #expand global encoding to sample size for each batch
        #concat with local encoding
        #transform encoding to batch*samples, inputfeatures
        cz = cz.unsqueeze(2).repeat(1, 1, local_code.shape[2])
        encoding = torch.cat([local_code, cz], dim=1)
        encoding = encoding.permute(0, 2, 1)
        encdim = encoding.shape
        encoding = torch.reshape(encoding, (encdim[0]*encdim[1], encdim[2]))

        #calculate gammas and betas for each resnet block
        # transform back to dimensions batch, features, samplesize
        film0 = torch.reshape(self.fc_cz_0(encoding), (encdim[0], encdim[1], self.hidden_size*2))
        gamma0, beta0 = torch.split(film0, self.hidden_size, dim=2)
        gamma0 = gamma0.permute(0, 2, 1)
        beta0 = beta0.permute(0, 2, 1)

        film1 = torch.reshape(self.fc_cz_1(encoding), (encdim[0], encdim[1], self.hidden_size*2))
        gamma1, beta1 = torch.split(film1, self.hidden_size, dim=2)
        gamma1 = gamma1.permute(0, 2, 1)
        beta1 = beta1.permute(0, 2, 1)

        film2 = torch.reshape(self.fc_cz_2(encoding), (encdim[0], encdim[1], self.hidden_size*2))
        gamma2, beta2 = torch.split(film2, self.hidden_size, dim=2)
        gamma2 = gamma2.permute(0, 2, 1)
        beta2 = beta2.permute(0, 2, 1)

        film3 = torch.reshape(self.fc_cz_3(encoding), (encdim[0], encdim[1], self.hidden_size*2))
        gamma3, beta3 = torch.split(film3, self.hidden_size, dim=2)
        gamma3 = gamma3.permute(0, 2, 1)
        beta3 = beta3.permute(0, 2, 1)

        film4 = torch.reshape(self.fc_cz_4(encoding), (encdim[0], encdim[1], self.hidden_size*2))
        gamma4, beta4 = torch.split(film4, self.hidden_size, dim=2)
        gamma4 = gamma4.permute(0, 2, 1)
        beta4 = beta4.permute(0, 2, 1)

        film5 = torch.reshape(self.fc_cz_5(encoding), (encdim[0], encdim[1], self.hidden_size*2))
        gamma5, beta5 = torch.split(film5, self.hidden_size, dim=2)
        gamma5 = gamma5.permute(0, 2, 1)
        beta5 = beta5.permute(0, 2, 1)

        film6 = torch.reshape(self.fc_cz_6(encoding), (encdim[0], encdim[1], self.hidden_size*2))
        gamma6, beta6 = torch.split(film6, self.hidden_size, dim=2)
        gamma6 = gamma6.permute(0, 2, 1)
        beta6 = beta6.permute(0, 2, 1)

        # !~!\\\
        osize = p.shape
        pts_flat = p.permute(2, 0, 1)
        pts_flat = torch.reshape(pts_flat, (-1, 3))
        pts_flat = pts_flat.type(torch.float)
        pts_flat = torch.cat((self.avals * \
                              torch.sin(torch.matmul(pts_flat,
                                                     torch.transpose(self.bvals, 0, 1).float())).double(),
                              self.avals * \
                              torch.cos(torch.matmul(pts_flat,
                                                     torch.transpose(self.bvals, 0, 1).float())).double()), dim=-1)

        pts_flat = torch.reshape(pts_flat, (osize[2], osize[0], 3 * self.PEL * 2))
        pts_flat = pts_flat.permute(1, 2, 0)
        # pts_flat = np.concatenate([self.avals * np.sin(pts_flat @ self.bvals.T),
        #                           self.avals * np.cos(pts_flat @ self.bvals.T)], axis=-1)
        net = self.conv_p(pts_flat.float())
        # ---#///

        #import pdb
        #pdb.set_trace()

        net = torch.reshape(net.permute(0, 2, 1), (-1, self.hidden_size))
        net = self.bn0(net)
        net = torch.reshape(net, (encdim[0], encdim[1], self.hidden_size)).permute(0, 2, 1)
        net = net*gamma0 + beta0
        net = self.block0(net)

        net = torch.reshape(net.permute(0, 2, 1), (-1, self.hidden_size))
        net = self.bn1(net)
        net = torch.reshape(net, (encdim[0], encdim[1], self.hidden_size)).permute(0, 2, 1)
        net = net*gamma1 + beta1
        net = self.block1(net)

        net = torch.reshape(net.permute(0, 2, 1), (-1, self.hidden_size))
        net = self.bn2(net)
        net = torch.reshape(net, (encdim[0], encdim[1], self.hidden_size)).permute(0, 2, 1)
        net = net*gamma2 + beta2
        net = self.block2(net)

        net = torch.reshape(net.permute(0, 2, 1), (-1, self.hidden_size))
        net = self.bn3(net)
        net = torch.reshape(net, (encdim[0], encdim[1], self.hidden_size)).permute(0, 2, 1)
        net = net*gamma3 + beta3
        net = self.block3(net)

        net = torch.reshape(net.permute(0, 2, 1), (-1, self.hidden_size))
        net = self.bn4(net)
        net = torch.reshape(net, (encdim[0], encdim[1], self.hidden_size)).permute(0, 2, 1)
        net = net*gamma4 + beta4
        net = self.block4(net)

        net = torch.reshape(net.permute(0, 2, 1), (-1, self.hidden_size))
        net = self.bn5(net)
        net = torch.reshape(net, (encdim[0], encdim[1], self.hidden_size)).permute(0, 2, 1)
        net = net*gamma5 + beta5
        net = self.block5(net)

        net = torch.reshape(net.permute(0, 2, 1), (-1, self.hidden_size))
        net = self.bn6(net)
        net = torch.reshape(net, (encdim[0], encdim[1], self.hidden_size)).permute(0, 2, 1)
        net = net*gamma6 + beta6
        net = self.block6(net)

        out = self.conv_out(self.actvn(net))
        out = torch.sigmoid(out)

        return out