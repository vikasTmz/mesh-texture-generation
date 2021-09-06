import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import distributions as dist
import trimesh
from mesh2tex.texnet.models import (
    image_encoder, decoder, discriminator, vae_encoder
)
import math
import os

encoder_dict = {
    'resnet18': image_encoder.Resnet18,
    'imageDGCNN': image_encoder.DGCNNImageResnetConv,
    'patchfeatures': image_encoder.PatchFeatureExtractor
}

decoder_dict = {
    'each_layer_c': decoder.DecoderEachLayerC,
    'each_layer_c_larger': decoder.DecoderEachLayerCLarger,
    'each_layer_c_larger_localGEO': decoder.DecoderEachLayerCLargerLOCALGEO,
    'each_layer_c_larger_localGEO_ImgEnc': decoder.DecoderEachLayerCLargerLOCALGEO,
    'each_layer_c_larger_localGEO_FiLM': decoder.DecoderEachLayerCLargerLOCALGEO_FiLM,
    'DecoderPE': decoder.DecoderPE,
    'DecoderPE_localGEO': decoder.DecoderPELOCALGEO,
    'DecoderPE_localGEO_FiLM': decoder.DecoderPELOCALGEO_FiLM,
    'DecoderPE_localGEO_FiLMseq': decoder.DecoderPELOCALGEO_FiLMseq,
    'DecoderPE_localGEO_FiLM_BN': decoder.DecoderPELOCALGEO_FiLM_BN,
}

discriminator_dict = {
    'resnet_conditional': discriminator.Resnet_Conditional,
}

vae_encoder_dict = {
    'resnet': vae_encoder.Resnet,
}


class TextureNetwork(nn.Module):
    def __init__(self, decoder, geometry_encoder, conditioning_encoder=None, encoder=None,
                 vae_encoder=None, p0_z=None, white_bg=False,
                 local_geo=None, encoder_type=None, combined=False,
                 pc_subsampling=None, cond_subsampling=None, texfield_subsampling=None, vis_savefeatures_dir=None):
        super().__init__()

        if p0_z is None:
            p0_z = dist.Normal(torch.tensor([]), torch.tensor([]))

        self.decoder = decoder
        self.encoder = encoder
        self.geometry_encoder = geometry_encoder
        self.conditioning_encoder = conditioning_encoder
        self.vae_encoder = vae_encoder
        self.p0_z = p0_z
        self.white_bg = white_bg
        self.local_geo = local_geo
        self.encoder_type = encoder_type
        self.combined = combined
        self.pc_subsampling = pc_subsampling
        self.cond_subsampling = cond_subsampling
        self.texfield_subsampling = texfield_subsampling
        self.viz_count = 0
        self.vis_savefeatures_dir = vis_savefeatures_dir

        # self.viewpoint = 0

    def forward(self, nocs_points, nocs_normals, mask, geometry,
                condition_img=None, condition_dgcnn=None, random_patches=None, z=None, sample=True,
                img_real=None, queryiteration_cfg=None):
        """Generate an image .

        Args:
            nocs_points (torch.FloatTensor): tensor of size B x 3 x (N * M)
                representing NOCS pointcloud
            nocs_normals (torch.FloatTensor): tensor if size B x 3 x (N * M)
                representing normals of NOCS pointcloud
            mask (torch.FloatTensor): tensor of size B x 3 x N x M
                representing mask of background from a given view point.
            geometry (dict): representation of geometry
            condition
            z
            sample (Boolean): wether to sample latent code or take MAP
        Returns:
            img (torch.FloatTensor): tensor of size B x 3 x N x M representing
                output image
        """

        def retrieve_local_encodings(geom_descr, start):
            '''
                Get the local encodings for the query points
            '''
            ''' ToDo: update the tensor names
            if self.local_geo == "GAUSS":
                """
                    Gaussian weighting
                """
                sigma = 0.0134
                geoLOCALdim = geom_descr['local'].size()[1]

                r_xyz1 = torch.sum(nocs_points * nocs_points, dim=1, keepdim=True)  # (B,N,1)
                r_xyz2 = torch.sum(geometry['points'] * geometry['points'], dim=1, keepdim=True)  # (B,M,1)        
                mul = torch.matmul(geometry['points'].permute(0,2,1), nocs_points)         # (B,M,N)
                dist = r_xyz2.permute(0,2,1) - 2 * mul + r_xyz1

                gauss = torch.exp((-1)*(dist/sigma**2))
                gauss = gauss.permute(0, 2, 1)
                geolocal = geom_descr['local'].permute(0, 2, 1)
                geolocal = torch.matmul(gauss, geolocal)
                geom_descr['local'] = geolocal.permute(0, 2, 1)

            elif self.local_geo == "ORG":
                """
                    Euclidean distance search
                """
                r_xyz1 = torch.sum(nocs_points * nocs_points, dim=1, keepdim=True)  # (B,N,1)
                r_xyz2 = torch.sum(geometry['points'] * geometry['points'], dim=1, keepdim=True)  # (B,M,1)        
                mul = torch.matmul(geometry['points'].permute(0,2,1), nocs_points)         # (B,M,N)
                dist = r_xyz2.permute(0,2,1) - 2 * mul + r_xyz1
                shortest = torch.argmin(dist, dim=1)
                geoLOCALdim = geom_descr['local'].size()[1]
                shortest= torch.unsqueeze(shortest, 1)
                shortest = shortest.repeat(1, geoLOCALdim, 1)
                geom_descr['local'] = torch.gather(geom_descr['local'], 2, shortest)

            elif self.local_geo == "SURFNORM":
                """
                    Use precomputed surface normals of NOCS pointcloud and get local
                    embedding by running DGCNN again
                """
                # ToDo -> with torch.no_grad(): should we disable gradient calculation
                # for this part?  and set requires_grad=True for nocs_geom_descr['local']
                nocs_geometry = {
                                'points':nocs_points, 
                                'normals': torch.cat([
                                        nocs_normals,
                                        torch.ones(batch_size, 1, nocs_normals.size()[-1]).cuda()
                                    ], dim=1)
                                }
                nocs_geom_descr = self.encode_geometry(nocs_geometry)
                geom_descr['local'] = nocs_geom_descr['local']
            '''
            if self.local_geo == "SINGLE_PASS":
                """
                    This is when query points are fed to combined DGCNN
                """
                geom_descr['local'] = geom_descr['local'][:, :, start:]

            return geom_descr

        batch_size, _, N, M = mask.size()

        """
            We don't need to call depth_map_to_3d as we are getting our pointcloud from the 
            NOCS map. This is done in the dataloader see .../data/fields.py
            # loc3d, mask = self.depth_map_to_3d(depth, cam_K, cam_W)
            # loc3d = loc3d.view(batch_size, 3, N * M)

        """
        # for j in [nocs_points, nocs_normals, mask, geometry['points'], geometry['normals'], condition_dgcnn['points'],
        #            condition_dgcnn['normals'], img_real]:
        #     print(torch.mean(j), torch.min(j), torch.max(j))
        # breakpoint()

        # Define source for dgcnn input based on whether or not using iterative prediction for visualizing
        dgcnn_input = {}
        dgcnn_input_cond = {}
        geosize = geometry['normals'].size()[-1]
        condsize = condition_dgcnn['normals'].size()[-1]
        querysize = nocs_normals.size()[-1]
        # print(geosize, condsize, querysize)
        num_iterations = 1
        setquerysize = querysize
        print_pix_L1 = None
        queryiteration = None
        if queryiteration_cfg is not None:
            queryiteration = queryiteration_cfg['queryiteration']
            print_pix_L1 = queryiteration_cfg['print_pix_L1']
        else:
            queryiteration = False
        if queryiteration:
            fullqueryimage = queryiteration_cfg['fullqueryimage']
            # img_size = queryiteration_cfg['img_size']
            setquerysize = queryiteration_cfg['setquerysize']
            if fullqueryimage:
                if querysize > 60000:
                    setquerysize = setquerysize * 3
                    print("TRIPLE SetQuerySize!", end=': ')
                elif querysize > 40000:
                    setquerysize = setquerysize * 2
                    print("DOUBLE SetQuerySize!", end=': ')
            print("QUERY SIZE = ",querysize)
            # torch.manual_seed(4)
            idx = torch.randperm(nocs_points.shape[-1]).to(device='cuda')
            # breakpoint()
            # nocs_points_rand = nocs_points[:, :, idx]
            # img_real_rand = img_real[:, :, idx]
            nocs_points = nocs_points[:, :, idx]
            img_real = img_real[:, :, idx]  # GEN:
            nocs_normals = nocs_normals[:, :, idx]

            if fullqueryimage:
                num_iterations = math.ceil(querysize / setquerysize)

        # \\\\ BEGIN ITERATION LOOP \\\\\
        for i in range(num_iterations):
            npslice = nocs_points[:, :, i * setquerysize:min((i + 1) * setquerysize, querysize)]
            nnslice = nocs_normals[:, :, i * setquerysize:min((i + 1) * setquerysize, querysize)]

            # initialize
            z = {'global': None, 'local': None, 'activations': None}
            if self.encoder is not None:
                '''
                    Image Encoder section
                '''
                # if self.combined == False:
                '''
                    If we are not combining the 2 pointclouds, then we have to
                    use the cond. encoder (either image or DGCNN)
                '''

                if self.encoder_type == 'resnet18':
                    z = self.encode(condition_img)
                    z['global'] = z['global'].cuda()
                if self.encoder_type == 'patchfeatures':
                    z = self.encode(condition_img, random_patches)
                    z['activations'] = z['activations'].cuda()
                    # for _b in range(batch_size):
                    #     z['activations'][_b,:]
                elif self.encoder_type == 'imageDGCNN':
                    z = self.encode(condition_dgcnn)
                    z['global'] = z['global'].cuda()
                    z['local'] = z['local'].cuda()
            elif z is None:
                z = self.get_z_from_prior((batch_size,), sample=sample)

            dgcnn_input['points'] = geometry['points']
            dgcnn_input['normals'] = geometry['normals']

            # Get Shape embeddings (global and local)
            if self.combined and self.conditioning_encoder is None:

                """
                    If we are combining the 2 pointclouds + query, concat the conditional pointclouds (and colors)
                    to the geometery pointcloud (and normals)
                """

                dgcnn_input['points'] = torch.cat([
                    geometry['points'],
                    condition_dgcnn['points'],
                    npslice  # query points
                ], dim=2)

                dgcnn_input['normals'] = torch.cat([
                    torch.cat([
                        geometry['normals'],
                        torch.zeros(batch_size, 1, geometry['normals'].size()[-1]).cuda()
                    ], dim=1),
                    torch.cat([
                        condition_dgcnn['normals'],  # this is actually colors
                        torch.ones(batch_size, 1, condition_dgcnn['normals'].size()[-1]).cuda()
                    ], dim=1),
                    torch.cat([
                        nnslice,  # query normals
                        torch.full((batch_size, 1, nnslice.size()[-1]), 1).cuda()
                        # torch.zeros(batch_size, 1, nnslice.size()[-1]).cuda()
                    ], dim=1)
                ], dim=2)
                start_index = self.pc_subsampling + self.cond_subsampling

            # Separate DGCNNs
            elif self.combined == False and self.conditioning_encoder is not None:
                '''combined geometry points and query points for the geometry DGCNN'''
                dgcnn_input['points'] = torch.cat([
                    geometry['points'],
                    npslice  # query points
                ], dim=2)
                dgcnn_input['normals'] = torch.cat([
                    geometry['normals'],
                    nnslice  # query normals
                ], dim=2)

                '''combined condition points and query points for the condition DGCNN'''
                dgcnn_input_cond['points'] = torch.cat([
                    condition_dgcnn['points'],
                    npslice  # query points
                ], dim=2)
                dgcnn_input_cond['normals'] = torch.cat([
                    z['activations'], # Using features instead of colors
                    nnslice  # query normals
                ], dim=2)

                start_index = self.pc_subsampling

                condition_descr = self.conditioning_encoder(dgcnn_input_cond)
                condition_descr = retrieve_local_encodings(condition_descr, self.cond_subsampling)
            # for i in [dgcnn_input['points'], dgcnn_input['normals']]:
            #     print(torch.mean(i).item(), torch.std(i).item())
            # breakpoint()
            geom_descr = self.encode_geometry(dgcnn_input)
            if 'local' in geom_descr:
                geom_descr = retrieve_local_encodings(geom_descr, start_index)
            # for i in [geom_descr['global'],  geom_descr['local']]:
            #     print(torch.mean(i).item(), torch.std(i).item())
            # breakpoint()

            if self.conditioning_encoder is not None:
                # ZERO-OUT GEOMETRIC OR CONDITIONING FEATURES BEFORE PASSING TO DECODER:
                # geom_descr['global'] = torch.zeros_like(geom_descr['global'])
                # geom_descr['local'] = torch.zeros_like(geom_descr['local'])
                # condition_descr['global'] = torch.zeros_like(condition_descr['global'])
                # condition_descr['local'] = torch.zeros_like(condition_descr['local'])
                # ToDo: should we concat geom and cond encodings or add them before
                # feeding them to FiLM
                geom_descr['global'] = torch.cat([
                    geom_descr['global'], condition_descr['global']
                ], dim=1)
                geom_descr['local'] = torch.cat([
                    geom_descr['local'], condition_descr['local']
                ], dim=1)

            xpred = self.decode(npslice, geom_descr, z)
            # print("========")
            # for j in [npslice, geom_descr['global'],  geom_descr['local'], xpred]:
            #     print(torch.mean(j).item(), torch.std(j).item())
            # breakpoint()
            if print_pix_L1:
                imgslice = img_real[:, :, i * setquerysize:min((i + 1) * setquerysize, querysize)]  # GEN:
                loss_it = F.l1_loss(xpred.float(), imgslice.float())  # GEN:
                print("loss_it ", i, ":", loss_it.item(), " ; ", imgslice.shape[-1])  # GEN:
            if i == 0:
                x = xpred
                if self.vis_savefeatures_dir is not None:
                    features_global = geom_descr['global']
                    features_local = geom_descr['local']
            else:
                x = torch.cat((x, xpred), -1)
                if self.vis_savefeatures_dir is not None:
                    features_global = torch.cat((features_global, geom_descr['global']), 0)
                    features_local = torch.cat((features_local, geom_descr['local']), -1)
        # //// END ITERATION LOOP /////

        if queryiteration:
            subsample, sortindex = torch.sort(idx)
            if not fullqueryimage:
                sortindex = sortindex[0:setquerysize]
            x = x[:, :, sortindex]
            if self.vis_savefeatures_dir is not None:
                features_local = features_local[:, :, sortindex]
                nocs_points = nocs_points[:, :, sortindex]

        """
            Save local features
            Start
        """
        if self.vis_savefeatures_dir is not None:
            #path = "./out/singleview/3dfuture_chair/combinedDGCNN_local_subsample_2050_SINGLEPASS_withoutnormals"
            #idx = 1
            # import pdb
            # pdb.set_trace()
            mask = mask[:, 0, :, :]
            mask = torch.squeeze(mask)
            if not os.path.exists(self.vis_savefeatures_dir):
                os.makedirs(self.vis_savefeatures_dir)
            torch.save(features_global, '%s/features_global_%d.pt'
                %(self.vis_savefeatures_dir, self.viz_count))
            torch.save(features_local, '%s/features_local_%d.pt'
                %(self.vis_savefeatures_dir, self.viz_count))
            torch.save(nocs_points, '%s/points_%d.pt'
               %(self.vis_savefeatures_dir, self.viz_count))
            torch.save(mask, '%s/mask_%d.pt'
               %(self.vis_savefeatures_dir, self.viz_count))
            self.viz_count += 1
        """
            Save local features
            END
        """

        '''
        As we are subsampling now, we can't transform it to an image,
        this is now done in the visualization side
        x = x.view(batch_size, 3, N, M)

        if self.white_bg is False:
            x_bg = torch.zeros_like(x)
        else:
            x_bg = torch.ones_like(x)

        # removed .permute(0, 1, 3, 2) : this was originally applied in depth_map_to_3d
        img = (mask * x) + (1 - mask) * x_bg
        '''
        if queryiteration and not fullqueryimage:
            x = (x, subsample)
        return x

    def load_mesh2facecenter(in_path):
        mesh = trimesh.load(in_path, process=False)
        faces_center = mesh.triangles_center
        return mesh, faces_center

    # ToDo: Modify this (multiple parts)
    def elbo(self, image_real, depth, cam_K, cam_W, geometry):
        batch_size, _, N, M = depth.size()

        assert (depth.size(1) == 1)
        assert (cam_K.size() == (batch_size, 3, 4))
        assert (cam_W.size() == (batch_size, 3, 4))

        loc3d, mask = self.depth_map_to_3d(depth, cam_K, cam_W)
        geom_descr = self.encode_geometry(geometry)

        q_z = self.infer_z(image_real, geom_descr)
        z = q_z.rsample()

        loc3d = loc3d.view(batch_size, 3, N * M)
        x = self.decode(loc3d, geom_descr, z)
        x = x.view(batch_size, 3, N, M)

        if self.white_bg is False:
            x_bg = torch.zeros_like(x)
        else:
            x_bg = torch.ones_like(x)

        image_fake = (mask * x).permute(0, 1, 3, 2) + (1 - mask.permute(0, 1, 3, 2)) * x_bg

        recon_loss = F.mse_loss(image_fake, image_real).sum(dim=-1)
        kl = dist.kl_divergence(q_z, self.p0_z).sum(dim=-1)
        elbo = recon_loss.mean() + kl.mean() / float(N * M * 3)
        return elbo, recon_loss.mean(), kl.mean() / float(N * M * 3), image_fake

    def encode(self, cond, random_patches=None):
        """Encode mesh using sampled 3D location on the mesh.

        Args:
            input_image (torch.FloatTensor): tensor of size B x 3 x N x M
                input image

        Returns:
            c (torch.FloatTensor): tensor of size B x C with encoding of
                the input image
        """
        z = self.encoder(cond, random_patches)
        return z

    def encode_geometry(self, geometry):
        """Encode mesh using sampled 3D location on the mesh.

        Args:
            geometry (dict): representation of teometry
        Returns:
            geom_descr (dict): geometry discriptor

        """
        geom_descr = self.geometry_encoder(geometry)
        return geom_descr

    def decode(self, loc3d, c, z):
        """Decode image from 3D locations, conditional encoding and latent
        encoding.

        Args:
            loc3d (torch.FloatTensor): tensor of size B x 3 x K
                with 3D locations of the query
            c (dictionary of size two torch.FloatTensor):
                tensor of size B x C with the global and or local encoding of
                the 3D meshes
            z (dictionary of size two torch.FloatTensor):
                tensor of size B x Z with global and or local latent codes
                derived from the conditioned image or sampled from latent space

        Returns:
            rgb (torch.FloatTensor): tensor of size B x 3 x N representing
                color at given 3d locations
        """
        rgb = self.decoder(loc3d, c, z)
        return rgb

    def depth_map_to_3d(self, depth, cam_K, cam_W):
        """Derive 3D locations of each pixel of a depth map.

        Args:
            depth (torch.FloatTensor): tensor of size B x 1 x N x M
                with depth at every pixel
            cam_K (torch.FloatTensor): tensor of size B x 3 x 4 representing
                camera matrices
            cam_W (torch.FloatTensor): tensor of size B x 3 x 4 representing
                world matrices
        Returns:
            loc3d (torch.FloatTensor): tensor of size B x 3 x N x M
                representing color at given 3d locations
            mask (torch.FloatTensor):  tensor of size B x 1 x N x M with
                a binary mask if the given pixel is present or not
        """

        assert (depth.size(1) == 1)
        batch_size, _, N, M = depth.size()
        device = depth.device
        # Turn depth around. This also avoids problems with inplace operations
        depth = -depth.permute(0, 1, 3, 2)

        zero_one_row = torch.tensor([[0., 0., 0., 1.]])
        zero_one_row = zero_one_row.expand(batch_size, 1, 4).to(device)

        # add row to world mat
        cam_W = torch.cat((cam_W, zero_one_row), dim=1)

        # clean depth image for mask
        mask = (depth.abs() != float("Inf")).float()
        depth[depth == float("Inf")] = 0
        depth[depth == -1 * float("Inf")] = 0

        # 4d array to 2d array k=N*M
        d = depth.reshape(batch_size, 1, N * M)

        # create pixel location tensor
        px, py = torch.meshgrid([torch.arange(0, N), torch.arange(0, M)])
        px, py = px.to(device), py.to(device)

        p = torch.cat((
            px.expand(batch_size, 1, px.size(0), px.size(1)),
            (M - py).expand(batch_size, 1, py.size(0), py.size(1))
        ), dim=1)
        p = p.reshape(batch_size, 2, py.size(0) * py.size(1))
        p = (p.float() / M * 2)

        # create terms of mapping equation x = P^-1 * d*(qp - b)
        P = cam_K[:, :2, :2].float().to(device)
        q = cam_K[:, 2:3, 2:3].float().to(device)
        b = cam_K[:, :2, 2:3].expand(batch_size, 2, d.size(2)).to(device)
        Inv_P = torch.inverse(P).to(device)

        rightside = (p.float() * q.float() - b.float()) * d.float()
        x_xy = torch.bmm(Inv_P, rightside)

        # add depth and ones to location in world coord system
        x_world = torch.cat((x_xy, d, torch.ones_like(d)), dim=1)

        # derive loactoion in object coord via loc3d = W^-1 * x_world
        Inv_W = torch.inverse(cam_W)
        loc3d = torch.bmm(
            Inv_W.expand(batch_size, 4, 4),
            x_world
        ).reshape(batch_size, 4, N, M)

        loc3d = loc3d[:, :3].to(device)
        mask = mask.to(device)
        return loc3d, mask

    def get_z_from_prior(self, size=torch.Size([]), sample=True):
        """Draw latent code z from prior either using sampling or
        using the MAP.

        Args:
            size (torch.Size): size of sample to draw.
            sample (Boolean): wether to sample or to use the MAP

        Return:
            z (torch.FloatTensor): tensor of shape *size x Z representing
                the latent code
        """
        if sample:
            z = self.p0_z.sample(size)
        else:
            z = self.p0_z.mean
            z = z.expand(*size, *z.size())

        return z

    def infer_z(self, image, c, **kwargs):
        if self.vae_encoder is not None:
            mean_z, logstd_z = self.vae_encoder(image, c, **kwargs)
        else:
            batch_size = image.size(0)
            mean_z = torch.empty(batch_size, 0).to(self._device)
            logstd_z = torch.empty(batch_size, 0).to(self._device)

        q_z = dist.Normal(mean_z, torch.exp(logstd_z))
        return q_z

    def infer_z_transfer(self, image, c, **kwargs):
        if self.vae_encoder is not None:
            mean_z, logstd_z = self.vae_encoder(image, c, **kwargs)
        else:
            batch_size = image.size(0)
            mean_z = torch.empty(batch_size, 0).to(self._device)
        return mean_z
