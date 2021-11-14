import torch
import numpy as np
import os
from trimesh.util import array_to_string
from mesh2tex import geometry
from torchvision.utils import save_image
from torch.nn.functional import interpolate
import cv2
import torch.nn.functional as F  # for printing masked-loss during generation


# TODO comment the generation functions


class Generator3D(object):
    def __init__(self, model, device=None, cfg=None):

        self.model = model
        self.device = device
        self.cfg = cfg

    def save_mesh(self, mesh, out_file, digits=10):
        '''
        Saving meshes to OFF file

        '''
        digits = int(digits)
        # prepend a 3 (face count) to each face
        if mesh.visual.face_colors is None:
            faces_stacked = np.column_stack((
                np.ones(len(mesh.faces)) * 3,
                mesh.faces)).astype(np.int64)
        else:
            assert (mesh.visual.face_colors.shape[0] == mesh.faces.shape[0])
            faces_stacked = np.column_stack((
                np.ones(len(mesh.faces)) * 3,
                mesh.faces, mesh.visual.face_colors[:, :3])).astype(np.int64)
        export = 'OFF\n'
        # the header is vertex count, face count, edge number
        export += str(len(mesh.vertices)) + ' ' + str(len(mesh.faces)) + ' 0\n'
        export += array_to_string(
            mesh.vertices, col_delim=' ', row_delim='\n', digits=digits) + '\n'
        export += array_to_string(faces_stacked, col_delim=' ', row_delim='\n')

        with open(out_file, 'w') as f:
            f.write(export)

        return mesh

    def generate_images_4eval_condi(self, batch, out_dir, model_names):
        '''
        Generate textures in the conditional setting (given image)

        '''

        # Extract depth, gt, camera info, shape pc and condition
        depth = batch['2d.depth'].to(self.device)
        img_real = batch['2d.img'].to(self.device)
        cam_K = batch['2d.camera_mat'].to(self.device)
        cam_W = batch['2d.world_mat'].to(self.device)
        mesh_repr = geometry.get_representation(batch, self.device)
        mesh_points = mesh_repr['points']
        mesh_normals = mesh_repr['normals']
        condition = batch['condition'].to(self.device)

        # Determine constants and check
        batch_size = depth.size(0)
        num_views = depth.size(1)

        # Define Output folders
        out_dir_real = out_dir + "/real/"
        out_dir_fake = out_dir + "/fake/"
        out_dir_condition = out_dir + "/condition/"
        if not os.path.exists(out_dir_real):
            os.makedirs(out_dir_real)
        if not os.path.exists(out_dir_fake):
            os.makedirs(out_dir_fake)
        if not os.path.exists(out_dir_condition):
            os.makedirs(out_dir_condition)

        # Batch loop
        for j in range(batch_size):

            # Expand shape info to tensors
            # for all views of the same objects
            geom_repr = {
                'points': mesh_points[j][:num_views].expand(
                    num_views, mesh_points.size(1),
                    mesh_points.size(2)),
                'normals': mesh_normals[j][:num_views].expand(
                    num_views, mesh_normals.size(1),
                    mesh_normals.size(2)),
            }

            depth_ = depth[j][:num_views]
            img_real_ = img_real[j][:num_views]
            condition_ = condition[j][:num_views].expand(
                num_views, condition.size(1),
                condition.size(2), condition.size(3))
            cam_K_ = cam_K[j][:num_views]
            cam_W_ = cam_W[j][:num_views]

            # Generate images and save
            self.model.eval()
            with torch.no_grad():
                img_fake = self.model(depth_, cam_K_, cam_W_,
                                      geom_repr, condition_)

            save_image(
                condition[j].cpu(),
                os.path.join(out_dir_condition,
                             '%s.png' % (model_names[j])))

            for v in range(num_views):
                save_image(
                    img_real_[v],
                    os.path.join(out_dir_real,
                                 '%s%03d.png' % (model_names[j], v)))
                save_image(
                    img_fake[v].cpu(),
                    os.path.join(out_dir_fake,
                                 '%s%03d.png' % (model_names[j], v)))

    def generate_images_4eval_condi_hd(self, batch, out_dir, model_names):
        '''
        Generate textures in hd images given condition

        '''

        # Get data
        nocs_points = batch['2d.nocs_points'].to(self.device, dtype=torch.float)
        nocs_normals = batch['2d.nocs_normals'].to(self.device, dtype=torch.float)

        nocs_pretrained = batch['2d.nocs_pretrained'].to(self.device, dtype=torch.float)
        nocs_feat_heatmap = batch['2d.nocs_feat_heatmap'].to(self.device, dtype=torch.float)
        nocs_eucld_heatmap = batch['2d.nocs_eucld_heatmap'].to(self.device, dtype=torch.float)

        img_real = batch['2d.img'].to(self.device)
        mask = batch['2d.mask'].to(self.device)

        condition_img = batch['condition.img'].to(self.device)
        condition_dgcnn = {'points': batch['condition.nocs_points'].to(self.device, dtype=torch.float),
                           'normals': batch['condition.nocs_colors'].to(self.device, dtype=torch.float)}

        mesh_repr = geometry.get_representation(batch, self.device)
        mesh_points = mesh_repr['points']
        mesh_normals = mesh_repr['normals']


        # condition = batch['condition']

        # Determine constants and check
        batch_size = img_real.size(0)
        num_views = img_real.size(1)

        # Define Output folders
        out_dir_real = out_dir + "/real/"
        out_dir_fake = out_dir + "/generated/"
        out_dir_condition = out_dir + "/condition/"
        if not os.path.exists(out_dir_real):
            os.makedirs(out_dir_real)
        if not os.path.exists(out_dir_fake):
            os.makedirs(out_dir_fake)
        if not os.path.exists(out_dir_condition):
            os.makedirs(out_dir_condition)

        # From generate options from config:
        queryiteration_cfg = {}
        # Query iteration?
        if 'queryiteration' in self.cfg['generation']:
            queryiteration = self.cfg['generation']['queryiteration']
        else:
            queryiteration = False
        queryiteration_cfg['queryiteration'] = queryiteration

        # Iterate until generating full image or predict only initial subsample?
        if 'fullqueryimage' in self.cfg['generation']:
            fullqueryimage = self.cfg['generation']['fullqueryimage']
        else:
            fullqueryimage = True
        queryiteration_cfg['fullqueryimage'] = fullqueryimage

        # Standard size of query subsampling to be used in query iteration? (default 2048)
        if 'setquerysize' in self.cfg['generation']:
            setquerysize = self.cfg['generation']['setquerysize']
        else:
            setquerysize = 2048
        queryiteration_cfg['setquerysize'] = setquerysize

        # Print masked L1 losses?
        if 'print_pix_L1' in self.cfg['generation']:
            print_pix_L1 = self.cfg['generation']['print_pix_L1']
        else:
            print_pix_L1 = False
        if not queryiteration:
            print_pix_L1 = False
        queryiteration_cfg['print_pix_L1'] = print_pix_L1

        # img_size (setting default to 256)
        if 'img_size' in self.cfg['data']:
            img_size = self.cfg['data']['img_size']
        else:
            img_size = 256
        queryiteration_cfg['img_size'] = img_size

        # Loop through batch and views, because of memory requirement
        viewbatchsize = 1
        viewbatchnum = int(num_views / viewbatchsize)
        for j in range(batch_size):
            if not queryiteration:
                for vidx in range(viewbatchnum):
                    lower = vidx * viewbatchsize
                    upper = (vidx + 1) * viewbatchsize

                    # Expand shape info to tensors
                    # for all views of the same objects
                    geom_repr = {
                        'points': mesh_points[j][:4].expand(
                            viewbatchsize, mesh_points.size(1),
                            mesh_points.size(2)),
                        'normals': mesh_normals[j][:4].expand(
                            viewbatchsize, mesh_normals.size(1),
                            mesh_normals.size(2)),
                    }

                    nocs_points_ = nocs_points[j][lower:upper].to(self.device)
                    nocs_normals_ = nocs_normals[j][lower:upper].to(self.device)
                    img_real_ = img_real[j][lower:upper]
                    mask_ = mask[j][lower:upper]
                    nocs_pretrained_ = nocs_pretrained[j][lower:upper].to(self.device)
                    nocs_feat_heatmap_ = nocs_feat_heatmap[j][lower:upper].to(self.device)
                    nocs_eucld_heatmap_ = nocs_eucld_heatmap[j][lower:upper].to(self.device)

                    if len(condition_img.size()) == 1:
                        condition_dgcnn_ = {
                            'points': condition_dgcnn['points'][j:j + 1].expand(viewbatchsize,
                                                                                condition_dgcnn['points'].size(1),
                                                                                condition_dgcnn['points'].size(2)),
                            'normals': condition_dgcnn['normals'][j:j + 1].expand(viewbatchsize,
                                                                                  condition_dgcnn['normals'].size(1),
                                                                                  condition_dgcnn['normals'].size(2)),
                        }
                        condition_img_ = condition_img[j:j + 1].expand(viewbatchsize)
                        # condition_ = condition[j:j+1].expand(viewbatchsize)
                    else:
                        # condition_ = condition[j:j+1][:4].expand(
                        #     viewbatchsize, condition.size(1),
                        #     condition.size(2), condition.size(3)).to(self.device)
                        condition_dgcnn_ = {
                            'points': condition_dgcnn['points'][j:j + 1][:4].expand(viewbatchsize,
                                                                                    condition_dgcnn['points'].size(1),
                                                                                    condition_dgcnn['points'].size(2)),
                            'normals': condition_dgcnn['normals'][j:j + 1][:4].expand(viewbatchsize,
                                                                                      condition_dgcnn['normals'].size(1),
                                                                                      condition_dgcnn['normals'].size(2)),
                        }
                        condition_img_ = condition_img[j:j + 1][:4].expand(viewbatchsize,
                                                                           condition_img.size(1),
                                                                           condition_img.size(2),
                                                                           condition_img.size(3)).to(self.device)

                    # Generate images and save
                    self.model.eval()
                    with torch.no_grad():
                        img_fake = self.model(
                                            nocs_points_, nocs_normals_, 
                                            nocs_pretrained_, nocs_feat_heatmap_, nocs_eucld_heatmap_,
                                            mask_, geom_repr, condition_img_, condition_dgcnn_,
                                            img_real=img_real_, queryiteration_cfg=queryiteration_cfg)

                    '''
                        Modify img_fake
                    '''
                    # img_fake = torch.sign(img_fake) * torch.exp(torch.abs(img_fake))


                    '''
                        From __init__.py forward() pass
                    '''
                    bs, _, N, M = mask_.size()
                    # img_fake += nocs_pretrained_
                    img_fake = img_fake.view(bs, 3, N, M)
                    x_bg = torch.zeros_like(img_fake)  # ToDo : check white_bg condition
                    img_fake = (mask_ * img_fake) + (1 - mask_) * x_bg

                    if len(condition_img.size()) != 1:
                        save_image(
                            condition_img[j].cpu(),
                            os.path.join(out_dir_condition,
                                         '%s.png' % (model_names[j])))

                        for v in range(viewbatchsize):
                            # condition_img_resize = condition_img[j].cpu()
                            # img_real_resize = img_real_[v].cpu().data.numpy()
                            # img_real_resize = np.transpose(img_real_resize, (1, 2, 0))
                            # img_real_resize = torch.from_numpy(
                            #     cv2.resize(img_real_resize, (256, 256), interpolation=cv2.INTER_AREA))
                            # img_fake_resize = img_fake[v].cpu().data.numpy()
                            # img_fake_resize = np.transpose(img_fake_resize, (1, 2, 0))
                            # img_fake_resize = torch.from_numpy(
                            #     cv2.resize(img_fake_resize, (256, 256), interpolation=cv2.INTER_AREA))
                            # print(torch.nn.functional.l1_loss(img_fake_resize.float(), img_real_resize.float()))
                            # save_image(torch.hstack((condition_img_resize,
                            #                          img_real_resize.permute(2, 0, 1),
                            #                          img_fake_resize.permute(2, 0, 1)))
                            #            , os.path.join(
                            #         out_dir_fake,
                            #         '%s%03d.png' % (model_names[j],
                            #                         vidx * viewbatchsize + v)))


                            save_image(
                                torch.squeeze(img_real_[v].cpu()),
                                os.path.join(
                                    out_dir_real,
                                    '%s%03d.png' % (model_names[j],
                                                    vidx * viewbatchsize + v)))
                            save_image(
                                torch.squeeze(img_fake[v].cpu()),
                                os.path.join(
                                    out_dir_fake,
                                    '%s%03d.png' % (model_names[j],
                                                    vidx * viewbatchsize + v)))


            else:
                geom_repr = {
                    'points': mesh_points[j][:4].expand(
                        viewbatchsize, mesh_points.size(1),
                        mesh_points.size(2)),
                    'normals': mesh_normals[j][:4].expand(
                        viewbatchsize, mesh_normals.size(1),
                        mesh_normals.size(2)),
                }

                nocs_points_ = nocs_points.to(self.device)
                nocs_normals_ = nocs_normals.to(self.device)
                img_real_ = img_real
                mask_ = mask.to(self.device)
                nocs_pretrained_ = nocs_pretrained.to(self.device)
                nocs_feat_heatmap_ = nocs_feat_heatmap.to(self.device)
                nocs_eucld_heatmap_ = nocs_eucld_heatmap.to(self.device)
                viewbatchsize = 1

                if len(condition_img.size()) == 1:
                    condition_dgcnn_ = {
                        'points': condition_dgcnn['points'][j:j + 1].expand(viewbatchsize,
                                                                            condition_dgcnn['points'].size(1),
                                                                            condition_dgcnn['points'].size(2)),
                        'normals': condition_dgcnn['normals'][j:j + 1].expand(viewbatchsize,
                                                                              condition_dgcnn['normals'].size(1),
                                                                              condition_dgcnn['normals'].size(2)),
                    }
                    condition_img_ = condition_img[j:j + 1].expand(viewbatchsize)
                    # condition_ = condition[j:j+1].expand(viewbatchsize)
                else:
                    # condition_ = condition[j:j+1][:4].expand(
                    #     viewbatchsize, condition.size(1),
                    #     condition.size(2), condition.size(3)).to(self.device)
                    condition_dgcnn_ = {
                        'points': condition_dgcnn['points'][j:j + 1][:4].expand(viewbatchsize,
                                                                                condition_dgcnn['points'].size(1),
                                                                                condition_dgcnn['points'].size(2)),
                        'normals': condition_dgcnn['normals'][j:j + 1][:4].expand(viewbatchsize,
                                                                                  condition_dgcnn['normals'].size(1),
                                                                                  condition_dgcnn['normals'].size(2)),
                    }
                    condition_img_ = condition_img[j:j + 1][:4].expand(viewbatchsize,
                                                                       condition_img.size(1),
                                                                       condition_img.size(2),
                                                                       condition_img.size(3)).to(self.device)

                orig_img = batch['2d.orig_img'].to(self.device)
                self.model.eval()
                with torch.no_grad():
                    pred = self.model(
                                        nocs_points_, nocs_normals_, 
                                        nocs_pretrained_, nocs_feat_heatmap_, nocs_eucld_heatmap_,
                                        mask_, geom_repr, condition_img_, condition_dgcnn_,
                                        img_real=img_real, queryiteration_cfg=queryiteration_cfg)

                map = torch.squeeze(mask)
                map = torch.reshape(map, (3, -1))
                map = map[0, :]
                map = torch.nonzero(map)
                if not fullqueryimage:
                    # haven't implemented this yet; would need to winnow map to subsample selection
                    img_fake, subsample = pred
                    map = map[subsample]
                else:
                    img_fake = pred
                map = map.repeat(1, 3)
                # img_fake += nocs_pretrained_
                xsrc = torch.squeeze(img_fake)
                xsrc = torch.transpose(xsrc, 0, 1)

                vis = torch.zeros(img_size ** 2, 3, dtype=xsrc.dtype).scatter_(0, map.cpu(), xsrc.cpu())
                vis = torch.transpose(vis, 0, 1)
                vis = torch.reshape(vis, (3, img_size, img_size))

                if self.cfg['generation']['cond_view'] is None:
                    cond_view = 0

                if len(condition_img.size()) != 1:
                    save_image(
                        condition_img[j].cpu(),
                        os.path.join(out_dir_condition,
                                     '%s_Q%s_C%s.png' % (model_names[j], str(self.cfg['generation']['query_view']),
                                                         str(cond_view))))

                # orig_img = torch.squeeze(orig_img)
                # orig_img = torch.reshape(orig_img, (3, 256, 256))
                save_image(
                    torch.squeeze(orig_img),
                    os.path.join(
                        out_dir_real,
                        '%s_Q%s_C%s.png' % (model_names[j], str(self.cfg['generation']['query_view']),
                                            str(cond_view))))
                save_image(
                    vis.cpu(),
                    os.path.join(
                        out_dir_fake,
                        '%s_Q%s_C%s.png' % (model_names[j], str(self.cfg['generation']['query_view']),
                                            str(cond_view))))

                if print_pix_L1:
                    loss = F.l1_loss(img_fake.float(), img_real.float())
                    # loss = F.l1_loss(img_fake.float(), img_real_subsample.float())
                    # weighting:
                    # loss = self.w_pix * loss_pix + self.w_gan * loss_gan
                    print("     -LOSS:  ", str(loss.item()))

                break

    def generate_images_4eval_vae(self, batch, out_dir, model_names):
        '''
        Generate texture using the VAE

        '''
        # Extract depth, gt, camera info, shape pc and condition
        depth = batch['2d.depth'].to(self.device)
        img_real = batch['2d.img'].to(self.device)
        cam_K = batch['2d.camera_mat'].to(self.device)
        cam_W = batch['2d.world_mat'].to(self.device)
        mesh_repr = geometry.get_representation(batch, self.device)
        mesh_points = mesh_repr['points']
        mesh_normals = mesh_repr['normals']

        # Determine constants and check
        batch_size = depth.size(0)
        num_views = depth.size(1)
        if depth.size(1) >= 10:
            num_views = 10

        # Define Output folders
        out_dir_real = out_dir + "/real/"
        out_dir_fake = out_dir + "/fake/"
        if not os.path.exists(out_dir_real):
            os.makedirs(out_dir_real)
        if not os.path.exists(out_dir_fake):
            os.makedirs(out_dir_fake)

        # batch loop
        for j in range(batch_size):
            geom_repr = {
                'points': mesh_points[j][:num_views].expand(
                    num_views, mesh_points.size(1), mesh_points.size(2)),
                'normals': mesh_normals[j][:num_views].expand(
                    num_views, mesh_normals.size(1), mesh_normals.size(2)),
            }
            depth_ = depth[j][:num_views]
            img_real_ = img_real[j][:num_views]
            cam_K_ = cam_K[j][:num_views]
            cam_W_ = cam_W[j][:num_views]

            # Sample latent code
            z_ = np.random.normal(0, 1, 512)
            inter = torch.from_numpy(z_).float().to(self.device)
            z = inter.expand(num_views, 512)

            # Generate images and save
            self.model.eval()
            with torch.no_grad():
                img_fake = self.model(depth_, cam_K_, cam_W_,
                                      geom_repr, z=z, sample=False)

            for v in range(num_views):
                save_image(
                    img_real_[v],
                    os.path.join(out_dir_real, '%s%03d.png'
                                 % (model_names[j], v)))
                save_image(
                    img_fake[v].cpu(),
                    os.path.join(out_dir_fake, '%s%03d.png'
                                 % (model_names[j], v)))

    def generate_images_4eval_vae_interpol(self, batch, out_dir, model_names):
        '''
        Interpolates between latent encoding
        of first and second element of batch

        '''
        # Extract depth, gt, camera info, shape pc and condition
        depth = batch['2d.depth'].to(self.device)
        img_real = batch['2d.img'].to(self.device)
        cam_K = batch['2d.camera_mat'].to(self.device)
        cam_W = batch['2d.world_mat'].to(self.device)
        mesh_repr = geometry.get_representation(batch, self.device)
        mesh_points = mesh_repr['points']
        mesh_normals = mesh_repr['normals']

        # Determine constants and check
        batch_size = depth.size(0)
        num_views = depth.size(1)
        if depth.size(1) >= 10:
            num_views = 10

        # Define Output folders
        out_dir_real = out_dir + "/real/"
        out_dir_fake = out_dir + "/fake/"
        if not os.path.exists(out_dir_real):
            os.makedirs(out_dir_real)
        if not os.path.exists(out_dir_fake):
            os.makedirs(out_dir_fake)

        # Derive latent texture code as starting point of interpolation
        geom_repr = {
            'points': mesh_points[:1],
            'normals': mesh_normals[:1],
        }
        self.model.eval()
        shape_encoding = self.model.encode_geometry(geom_repr)
        image_input = img_real[0][:1]
        img = interpolate(image_input, size=[128, 128])
        latent_input = self.model.infer_z_transfer(img, shape_encoding)

        # Derive latent texture code as end point of interpolation
        geom_repr2 = {
            'points': mesh_points[1:2],
            'normals': mesh_normals[1:2],
        }
        shape_encoding2 = self.model.encode_geometry(geom_repr2)
        image_input2 = img_real[1][:1]
        img2 = interpolate(image_input2, size=[128, 128])
        latent_input2 = self.model.infer_z_transfer(img2, shape_encoding2)

        # Derive stepsize
        steps = 20
        step = (latent_input2 - latent_input) / steps

        # batch loop
        for j in range(1, batch_size):

            geom_repr = {
                'points': mesh_points[j][:num_views].expand(
                    num_views, mesh_points.size(1), mesh_points.size(2)),
                'normals': mesh_normals[j][:num_views].expand(
                    num_views, mesh_normals.size(1), mesh_normals.size(2)),
            }

            depth_ = depth[j][:num_views]
            img_real_ = img_real[j][:num_views]
            cam_K_ = cam_K[j][:num_views]
            cam_W_ = cam_W[j][:num_views]

            self.model.eval()
            # steps loop
            for num in range(steps):
                inter = latent_input + step * num
                z = inter.expand(num_views, 512)
                with torch.no_grad():
                    img_fake = self.model(depth_, cam_K_, cam_W_,
                                          geom_repr, z=z, sample=False)
                for v in range(1):
                    save_image(
                        img_real_[v],
                        os.path.join(
                            out_dir_real, '%s%03d_%03d.png'
                                          % (model_names[j], v, num)))
                    save_image(
                        img_fake[v].cpu(),
                        os.path.join(
                            out_dir_fake, '%s%03d_%03d.png'
                                          % (model_names[j], v, num)))

    def generate_images_4eval_gan(self, batch, out_dir, model_names):
        '''
        Generate Texture  using a GAN

        '''
        # Extract depth, gt, camera info, shape pc and condition
        depth = batch['2d.depth'].to(self.device)
        img_real = batch['2d.img'].to(self.device)
        cam_K = batch['2d.camera_mat'].to(self.device)
        cam_W = batch['2d.world_mat'].to(self.device)
        mesh_repr = geometry.get_representation(batch, self.device)
        mesh_points = mesh_repr['points']
        mesh_normals = mesh_repr['normals']

        # Determine constants and check
        batch_size = depth.size(0)
        num_views = depth.size(1)
        if depth.size(1) >= 10:
            num_views = 10

        # Define Output folders
        out_dir_real = out_dir + "/real/"
        out_dir_fake = out_dir + "/fake/"
        out_dir_condition = out_dir + "/condition/"
        if not os.path.exists(out_dir_real):
            os.makedirs(out_dir_real)
        if not os.path.exists(out_dir_fake):
            os.makedirs(out_dir_fake)
        if not os.path.exists(out_dir_condition):
            os.makedirs(out_dir_condition)

        # batch loop
        for j in range(batch_size):

            geom_repr = {
                'points': mesh_points[j][:num_views].expand(
                    num_views, mesh_points.size(1),
                    mesh_points.size(2)),
                'normals': mesh_normals[j][:num_views].expand(
                    num_views, mesh_normals.size(1),
                    mesh_normals.size(2)),
            }

            depth_ = depth[j][:num_views]
            img_real_ = img_real[j][:num_views]
            cam_K_ = cam_K[j][:num_views]
            cam_W_ = cam_W[j][:num_views]

            self.model.eval()
            with torch.no_grad():
                img_fake = self.model(depth_, cam_K_, cam_W_,
                                      geom_repr, sample=False)
            for v in range(num_views):
                save_image(
                    img_real_[v],
                    os.path.join(
                        out_dir_real, '%s%03d.png' % (model_names[j], v)))
                save_image(
                    img_fake[v].cpu(),
                    os.path.join(
                        out_dir_fake, '%s%03d.png' % (model_names[j], v)))


def make_3d_grid(bb_min, bb_max, shape):
    '''
    Outputs gird points of a 3d grid

    '''
    size = shape[0] * shape[1] * shape[2]

    pxs = torch.linspace(bb_min[0], bb_max[0], shape[0])
    pys = torch.linspace(bb_min[1], bb_max[1], shape[1])
    pzs = torch.linspace(bb_min[2], bb_max[2], shape[2])

    pxs = pxs.view(-1, 1, 1).expand(*shape).contiguous().view(size)
    pys = pys.view(1, -1, 1).expand(*shape).contiguous().view(size)
    pzs = pzs.view(1, 1, -1).expand(*shape).contiguous().view(size)
    p = torch.stack([pxs, pys, pzs], dim=1)

    return p
