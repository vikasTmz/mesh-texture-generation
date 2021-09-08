import os
import copy
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import torch.autograd as autograd
from torchvision.utils import save_image
from mesh2tex import geometry
from mesh2tex.training import BaseTrainer
import mesh2tex.utils.FID.feature_l1 as feature_l1
import mesh2tex.utils.SSIM_L1.ssim_l1_score as SSIM

from mesh2tex.texnet.model import PointNet, DGCNN_cls

class Args(object):
    """docstring for args"""
    def __init__(self):
        super().__init__()
        self.model = 'dgcnn'
        self.batch_size = 6
        self.seed = 1
        self.num_points = 2048
        self.dropout = 0.5
        self.emb_dims = 1024
        self.k = 40
        self.model_path = 'mesh2tex/texnet/pretrained/model.cls.2048.t7'

class Trainer(BaseTrainer):
    '''
    Subclass of Basetrainer for defining train_step, eval_step and visualize
    '''
    def __init__(self, model_g, model_d,
                 optimizer_g, optimizer_d,
                 ma_beta=0.99, gp_reg=10.,
                 w_pix=0., w_gan=0., w_vae=0.,
                 experiment='conditional',
                 gan_type='standard',
                 loss_type='L1',
                 multi_gpu=False,
                 **kwargs):

        # Initialize base trainer
        super().__init__(**kwargs)

        # Models and optimizers
        self.model_g = model_g
        self.model_d = model_d

        self.model_g_ma = copy.deepcopy(model_g)

        for p in self.model_g_ma.parameters():
            p.requires_grad = False
        self.model_g_ma.eval()

        self.optimizer_g = optimizer_g
        self.optimizer_d = optimizer_d
        self.loss_type = loss_type
        self.experiment = experiment
        # Attributes
        self.gp_reg = gp_reg
        self.ma_beta = ma_beta
        self.gan_type = gan_type
        self.multi_gpu = multi_gpu
        self.w_pix = w_pix
        self.w_vae = w_vae
        self.w_gan = w_gan
        self.pix_loss = w_pix != 0
        self.vae_loss = w_vae != 0
        self.gan_loss = w_gan != 0
        if self.vae_loss and self.pix_loss:
            print('Not possible to combine pix and vae loss')
        # Checkpointer
        if self.gan_loss is True:
            self.checkpoint_io.register_modules(
                model_g=self.model_g, model_d=self.model_d,
                model_g_ma=self.model_g_ma,
                optimizer_g=self.optimizer_g,
                optimizer_d=self.optimizer_d,
            )
        else:
            self.checkpoint_io.register_modules(
                model_g=self.model_g, model_d=self.model_d,
                model_g_ma=self.model_g_ma,
                optimizer_g=self.optimizer_g,
            )

        # pre-trained DGCNN
        self.args = Args()
        device = torch.device("cuda")
        self.model_ptdgcnn = DGCNN_cls(self.args).to(device)
        self.memory_limit_batch = 32
        self.sample_size = 5

        print('w_pix: %f w_gan: %f w_vae: %f'
              % (self.w_pix, self.w_gan, self.w_vae))

    def train_step(self, batch, epoch_it, it):
        '''
        A single training step for the conditional or generative experiment
        Output:
            Losses
        '''
        batch_model0, batch_model1 = batch
        if self.experiment == 'conditional':
            loss_con = self.train_step_cond(batch_model0)
            if self.gan_loss is True:
                loss_d = self.train_step_d(batch_model1)
            else:
                loss_d = 0

            losses = {
                'loss_con': loss_con,
                'loss_d': loss_d,
            }
        
        elif self.experiment == 'generative':
            loss_g = self.train_step_g(batch_model0)
            if self.gan_loss is True:
                loss_d = self.train_step_d(batch_model1)
            else:
                loss_d = 0
            losses = {
                'loss_g': loss_g,
                'loss_d': loss_d,
            }

        return losses

    def train_step_d(self, batch):  # ToDo: Modify this
        '''
        A single train step of the discriminator
        '''
        model_d = self.model_d
        model_g = self.model_g

        model_d.train()
        model_g.train()

        if self.multi_gpu:
            model_d = nn.DataParallel(model_d)
            model_g = nn.DataParallel(model_g)

        self.optimizer_d.zero_grad()

        # Get data
        depth = batch['2d.depth'].to(self.device)
        img_real = batch['2d.img'].to(self.device)
        cam_K = batch['2d.camera_mat'].to(self.device)
        cam_W = batch['2d.world_mat'].to(self.device)
        mesh_repr = geometry.get_representation(batch, self.device)
        condition = batch['condition'].to(self.device)

        # Loss on real
        img_real.requires_grad_()
        d_real = model_d(img_real, depth, mesh_repr)
        
        dloss_real = self.compute_gan_loss(d_real, 1)
        dloss_real.backward(retain_graph=True)

        # R1 Regularizer
        reg = self.gp_reg * compute_grad2(d_real, img_real).mean()
        reg.backward()

        # Loss on fake
        with torch.no_grad():
            if self.vae_loss is True:
                loss_vae, re, kl, img_fake = model_g.elbo(img_real, depth,
                                                          cam_K, cam_W,
                                                          mesh_repr)
            elif self.gan_loss is True:
                img_fake = model_g(depth, cam_K, cam_W, mesh_repr, condition)

        d_fake = model_d(img_fake, depth, mesh_repr)
       
        dloss_fake = self.compute_gan_loss(d_fake, 0)
        dloss_fake.backward()

        # Gradient step
        self.optimizer_d.step()

        return self.w_gan * (dloss_fake.item() + dloss_real.item())

    def train_step_g(self, batch):  # ToDo: Modify this
        '''
        A single train step of the generator part of generative model 
        (VAE: Encoder+Decoder and GAN: Generator)
        '''
        model_d = self.model_d
        model_g = self.model_g

        model_d.train()
        model_g.train()

        if self.multi_gpu:
            model_d = nn.DataParallel(model_d)
            model_g = nn.DataParallel(model_g)

        self.optimizer_g.zero_grad()

        # Get data
        depth = batch['2d.depth'].to(self.device)
        img_real = batch['2d.img'].to(self.device)
        cam_K = batch['2d.camera_mat'].to(self.device)
        cam_W = batch['2d.world_mat'].to(self.device)
        mesh_repr = geometry.get_representation(batch, self.device)

        # Loss on fake
        loss_vae = 0
        loss_gan = 0

        # Forward part and loss derivation for given experiment
        if self.vae_loss is True:          
            loss_vae, re, kl, img_fake = model_g.elbo(img_real, depth,
                                                      cam_K, cam_W, 
                                                      mesh_repr)
            if self.gan_loss is True:
                d_fake = model_d(img_fake, depth, mesh_repr)
                loss_gan = self.compute_gan_loss(d_fake, 1)
        elif self.gan_loss is True:
            img_fake = model_g(depth, cam_K, cam_W, mesh_repr)
            d_fake = model_d(img_fake, depth, mesh_repr)
            loss_gan = self.compute_gan_loss(d_fake, 1)

        # weighting of losses (128*128*3=49152)
        loss = self.w_vae * loss_vae + self.w_gan * loss_gan
        loss.backward()

        # Gradient step
        self.optimizer_g.step()

        # Update moving average
        # self.update_moving_average()

        return loss.item()

    def train_step_cond(self, batch):
        '''
        A single train step of the conditional model
        with or w/o generator part of adversarial loss
        '''
        model_d = self.model_d
        model_g = self.model_g

        model_ptdgcnn = self.model_ptdgcnn
        model_ptdgcnn = nn.DataParallel(model_ptdgcnn)
        model_ptdgcnn.load_state_dict(torch.load(self.args.model_path))
        model_ptdgcnn = model_ptdgcnn.eval()

        model_d.train()
        model_g.train()

        if self.multi_gpu:
            model_d = nn.DataParallel(model_d)
            model_g = nn.DataParallel(model_g)

        self.optimizer_g.zero_grad()

        # Get data
        nocs_points = batch['2d.nocs_points'].to(self.device, dtype=torch.float)
        nocs_normals = batch['2d.nocs_normals'].to(self.device, dtype=torch.float)
        img_real = batch['2d.img'].to(self.device)
        mask = batch['2d.mask'].to(self.device)
        random_patches = batch['condition.patches'].to(self.device, dtype=torch.float)
        query_points_trans = batch['2d.nocs_points_trans'].to(self.device, dtype=torch.float)
        
        mesh_repr = geometry.get_representation(batch, self.device)
        
        condition_img = batch['condition.img'].to(self.device)
        condition_dgcnn = {'points':  batch['condition.nocs_points'].to(self.device, dtype=torch.float),
                            'normals': batch['condition.nocs_colors'].to(self.device, dtype=torch.float)}
        condition_points = batch['condition.nocs_points_trans'].to(self.device, dtype=torch.float)
        # Loss on fake
        img_fake = model_g(nocs_points, nocs_normals, mask, mesh_repr,
                             condition_img, condition_dgcnn, random_patches=random_patches)

        with torch.no_grad():
            condition_points = torch.cat((
                                    torch.cat(query_points_trans.size(2)*[condition_points[:,:,: condition_dgcnn['points'].size(2)-1]]), 
                                    (query_points_trans.permute(0,2,1)).reshape(query_points_trans.size(0) * query_points_trans.size(2), query_points_trans.size(1), 1)
                                    ), dim=2)

            batch_counter = 0
            point_counter = 0
            colors = torch.zeros(img_real.size())

            for i in range(0,condition_points.size(0),self.memory_limit_batch):
                pretrained_encodings = model_ptdgcnn(condition_points[i:i+self.memory_limit_batch,:,:])
                closests = torch.cdist(pretrained_encodings[:,:,-1:].permute(0,2,1),
                                        pretrained_encodings[:,:,:-1].permute(0,2,1),p=2)
                closests = torch.argsort(closests, dim=2)
                if point_counter + self.memory_limit_batch > condition_dgcnn['points'].size(2):
                    point_counter = 0
                    batch_counter += 1

                colors[batch_counter,:,point_counter:point_counter+self.memory_limit_batch] = \
                        torch.mean(condition_dgcnn['normals'][batch_counter,:,closests[:self.memory_limit_batch,0,:self.sample_size]], dim=2)
                point_counter += self.memory_limit_batch


        loss_pix = 0
        loss_gan = 0
        colors = colors.to(self.device)

        if self.pix_loss is True:
            loss_pix = self.compute_loss(img_fake, img_real - colors)
        if self.gan_loss is True:
            d_fake = model_d(img_fake, depth, mesh_repr)  # ToDo: Modify this
            loss_gan = self.compute_gan_loss(d_fake, 1)

        # weighting
        loss = self.w_pix * loss_pix + self.w_gan * loss_gan
        loss.backward()

        # Gradient step
        self.optimizer_g.step()

        # Update moving average
        # self.update_moving_average()

        return loss.item()

    def compute_loss(self, img_fake, img_real):
        '''
        Compute Pixelloss
        '''
        if self.loss_type == 'L2':
            loss = F.mse_loss(img_fake, img_real)
        elif self.loss_type == 'L1':
            loss = F.l1_loss(img_fake.float(), img_real.float())
        else:
            raise NotImplementedError

        return loss

    def compute_gan_loss(self, d_out, target):
        '''
        Compute GAN loss (standart cross entropy or wasserstein distance)
        !!! Without Regularizer
        '''
        targets = d_out.new_full(size=d_out.size(), fill_value=target)

        if self.gan_type == 'standard':
            loss = F.binary_cross_entropy_with_logits(d_out, targets)
        elif self.gan_type == 'wgan':
            loss = (2*target - 1) * d_out.mean()
        else:
            raise NotImplementedError

        return loss

    def eval_step(self, batch):
        '''
        Evaluation step with L1, SSIM, featl1 metrics
        '''
        nocs_points = batch['2d.nocs_points'].to(self.device, dtype=torch.float)
        nocs_normals = batch['2d.nocs_normals'].to(self.device, dtype=torch.float)
        img_real = batch['2d.img'].to(self.device)
        mask = batch['2d.mask'].to(self.device)
        random_patches = batch['condition.patches'].to(self.device, dtype=torch.float)
        query_points_trans = batch['2d.nocs_points_trans'].to(self.device, dtype=torch.float)

        mesh_repr = geometry.get_representation(batch, self.device)

        condition_img = batch['condition.img'].to(self.device)
        condition_dgcnn = {'points':  batch['condition.nocs_points'].to(self.device, dtype=torch.float),
                            'normals': batch['condition.nocs_colors'].to(self.device, dtype=torch.float)}
        condition_points = batch['condition.nocs_points_trans'].to(self.device, dtype=torch.float)

        # Get model
        model_ptdgcnn = self.model_ptdgcnn
        model_ptdgcnn = nn.DataParallel(model_ptdgcnn)
        model_ptdgcnn.load_state_dict(torch.load(self.args.model_path))
        model_ptdgcnn = model_ptdgcnn.eval()

        model_g = self.model_g
        model_g.eval()

        if self.multi_gpu:
            model_g = nn.DataParallel(model_g)

        # Predict
        with torch.no_grad():
            img_fake = model_g(nocs_points, nocs_normals, mask, mesh_repr,
                                condition_img, condition_dgcnn, random_patches=random_patches)

            condition_points = torch.cat((
                        torch.cat(query_points_trans.size(2)*[condition_points[:,:,:condition_dgcnn['points'].size(2)-1]]), 
                        (query_points_trans.permute(0,2,1)).reshape(query_points_trans.size(0) * query_points_trans.size(2), query_points_trans.size(1), 1)
                        ), dim=2)

            batch_counter = 0
            point_counter = 0
            colors = torch.zeros(img_real.size())

            for i in range(0,condition_points.size(0),self.memory_limit_batch):
                pretrained_encodings = model_ptdgcnn(condition_points[i:i+self.memory_limit_batch,:,:])
                closests = torch.cdist(pretrained_encodings[:,:,-1:].permute(0,2,1),
                                        pretrained_encodings[:,:,:-1].permute(0,2,1),p=2)
                closests = torch.argsort(closests, dim=2)
                if point_counter + self.memory_limit_batch > condition_dgcnn['points'].size(2):
                    point_counter = 0
                    batch_counter += 1

                colors[batch_counter,:,point_counter:point_counter+self.memory_limit_batch] = \
                        torch.mean(condition_dgcnn['normals'][batch_counter,:,closests[:self.memory_limit_batch,0,:self.sample_size]], dim=2)
                point_counter += self.memory_limit_batch

        colors = colors.to(self.device)
        # batch_size, _, N, M = mask.size()
        # img_fake = img_fake.view(batch_size, 3, N, M)
        # img_real = img_real.view(batch_size, 3, N, M)
        # x_bg = torch.zeros_like(img_fake) # ToDo
        # img_fake = (mask * img_fake) + (1 - mask) * x_bg
        # img_real = (mask * img_real) + (1 - mask) * x_bg
        
        # Derive metrics
        # ToDo: Iterate over 2048 points to compute this
        loss_val = self.compute_loss(img_fake, img_real - colors)
        ssim, l1 = 0.0, 0.0 #SSIM.calculate_ssim_l1_given_tensor(img_fake, img_real)
        featl1 = 0.0 #feature_l1.calculate_feature_l1_given_tensors(
            # img_fake, img_real, img_real.size(0), True, 2048)

        loss_val_dict = {'loss_val': loss_val.item(), 'SSIM': ssim, 
                         'featl1': featl1}
        return loss_val_dict

    def visualize(self, batch, epIt = -1):
        '''
        Visualization step
        '''
        nocs_points = batch['2d.nocs_points'].to(self.device, dtype=torch.float)
        nocs_normals = batch['2d.nocs_normals'].to(self.device, dtype=torch.float)
        img_real = batch['2d.img'].to(self.device)
        mask = batch['2d.mask'].to(self.device)
        random_patches = batch['condition.patches'].to(self.device, dtype=torch.float)

        mesh_repr = geometry.get_representation(batch, self.device)

        condition_img = batch['condition.img'].to(self.device)
        condition_dgcnn = {'points':  batch['condition.nocs_points'].to(self.device, dtype=torch.float),
                            'normals': batch['condition.nocs_colors'].to(self.device, dtype=torch.float)}
        # determine constants
        batch_size = img_real.size(0)
        num_views = img_real.size(1)
        # assert(num_views == 5)

        mesh_points = mesh_repr['points']
        mesh_normals = mesh_repr['normals']

        # batch loop
        for j in range(mesh_points.size(0)): #batch_size):
            # Gather input information on shape, ncos and condition
            geom_repr = {
                'points': mesh_points[j].expand(num_views,
                                                mesh_points.size(1),
                                                mesh_points.size(2)),
                'normals': mesh_normals[j].expand(num_views,
                                                  mesh_normals.size(1),
                                                  mesh_normals.size(2)),
            }

            nocs_points_ = nocs_points[j]
            nocs_normals_ = nocs_normals[j]

            img_real_ = img_real[j]
            mask_ = mask[j]
            random_patches_ = random_patches[j]

            if len(condition_img.size()) == 1:
                condition_dgcnn_ = {
                'points': condition_dgcnn['points'][j].expand(num_views,
                                                condition_dgcnn['points'].size(1),
                                                condition_dgcnn['points'].size(2)),
                'normals': condition_dgcnn['normals'][j].expand(num_views,
                                                  condition_dgcnn['normals'].size(1),
                                                  condition_dgcnn['normals'].size(2)),
                }
                condition_img_ = condition_img[j].expand(num_views)

            else:
                condition_dgcnn_ = {
                'points': condition_dgcnn['points'][j].expand(num_views,
                                                condition_dgcnn['points'].size(1),
                                                condition_dgcnn['points'].size(2)),
                'normals': condition_dgcnn['normals'][j].expand(num_views,
                                                  condition_dgcnn['normals'].size(1),
                                                  condition_dgcnn['normals'].size(2)),
                }
                condition_img_ = condition_img[j].expand(num_views,
                                                 condition_img.size(1),
                                                 condition_img.size(2),
                                                 condition_img.size(3))
            #~~~\\\\\\\\\\
            saveidfake = str(j+1) + "." + str(epIt).rjust(6, '0')
            saveidcond = str(j+1) + "." + str(epIt).rjust(6, '0')
            #~~~//////////

            # save real images
            save_image(img_real_,
                       os.path.join(self.vis_dir, 'real_%i.png' % j))

            #~~~ saving with saveidcond, saveidfake
            # predict fake images and save
            self.model_g.eval()
            with torch.no_grad():
                img_fake = self.model_g(nocs_points_, nocs_normals_, mask_,
                                        geom_repr, condition_img_, condition_dgcnn_, random_patches=random_patches_)

            '''
                From __init__.py forward() pass
            '''
            bs, _, N, M = mask_.size()
            img_fake = img_fake.view(bs, 3, N, M)
            x_bg = torch.zeros_like(img_fake) # ToDo : check white_bg condition
            img_fake = (mask_ * img_fake.double()) + (1 - mask_) * x_bg.double()

            save_image(img_fake.cpu(),
                       os.path.join(self.vis_dir, 'fake_%s.png' % saveidfake))

            # save condition images
            if len(condition_img_.size()) != 1:
                save_image(condition_img_.cpu(),
                           os.path.join(self.vis_dir, 'condition_%s.png' % saveidcond))
            else:
                np.savetxt(os.path.join(self.vis_dir, 'condition_%s.txt' % saveidcond), 
                           condition_img_.cpu())
            #---#///

    def update_moving_average(self):
        '''
        Update moving average
        '''
        param_dict_src = dict(self.model_g.named_parameters())
        beta = self.ma_beta
        for p_name, p_tgt in self.model_g_ma.named_parameters():
            p_src = param_dict_src[p_name]
            assert(p_src is not p_tgt)
            with torch.no_grad():
                p_ma = beta * p_tgt + (1. - beta) * p_src
            p_tgt.copy_(p_ma)


def compute_grad2(d_out, x_in):
    '''
    Derive L2-Gradient penalty for regularizing the GAN
    '''
    batch_size = x_in.size(0)
    grad_dout = autograd.grad(
        outputs=d_out.sum(), inputs=x_in,
        create_graph=True, retain_graph=True, only_inputs=True
    )[0]
    grad_dout2 = grad_dout.pow(2)
    assert(grad_dout2.size() == x_in.size())
    reg = grad_dout2.view(batch_size, -1).sum(1)
    return reg
