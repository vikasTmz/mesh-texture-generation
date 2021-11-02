
import torch
import torch.nn as nn
import torch.distributions as dist
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from mesh2tex import data, geometry
from mesh2tex.texnet import training, generation
from mesh2tex.texnet import models


def get_models(cfg, dataset=None, device=None):
    # Get configs
    encoder = cfg['model']['encoder']
    decoder = cfg['model']['decoder']
    geometry_encoder = cfg['model']['geometry_encoder']
    conditioning_encoder = cfg['model']['conditioning_encoder']
    vae_encoder = cfg['model']['vae_encoder']
    discriminator = cfg['model']['discriminator']

    encoder_kwargs = cfg['model']['encoder_kwargs']
    decoder_kwargs = cfg['model']['decoder_kwargs']
    geometry_encoder_kwargs = cfg['model']['geometry_encoder_kwargs']
    discriminator_kwargs = cfg['model']['discriminator_kwargs']
    vae_encoder_kwargs = cfg['model']['vae_encoder_kwargs']
    img_size = cfg['data']['img_size']
    z_dim = cfg['model']['z_dim']
    c_dim = cfg['model']['c_dim']
    white_bg = cfg['model']['white_bg']
    local_geo = cfg['model']['local_geo']
    input_dim = cfg['model']['input_dim']
    combined = cfg['model']['combined']

    pc_subsampling = cfg['training']['pc_subsampling']
    cond_subsampling = cfg['training']['cond_subsampling']
    texfield_subsampling = cfg['training']['texfield_subsampling']

    if 'vis_savefeatures_dir' in cfg['test']:
        vis_savefeatures_dir = cfg['test']['vis_savefeatures_dir']
    else:
        vis_savefeatures_dir = None

    # Create generator
    # If we are combining pointcloud, we don't want to use the conditional encoder
    # This assert statement is to ensure the config is set correctly
    # if (combined == True and z_dim == 0) or (combined == False and z_dim > 0):
        # pass
    # else:
        # raise Exception('Incorrect config.yaml file: this combination doesnt work!')

    if encoder == "idx":
        encoder = nn.Embedding(len(dataset), c_dim)
    elif encoder is not None:
        encoder = models.encoder_dict[encoder](
            z_dim=z_dim, dim=input_dim, **encoder_kwargs
        ).to(device)

    decoder = models.decoder_dict[decoder](
        c_dim=c_dim, z_dim=z_dim, **decoder_kwargs
    ).to(device)

    if geometry_encoder is not None:
        geometry_encoder = geometry.encoder_dict[geometry_encoder](
            c_dim=c_dim, dim=input_dim, **geometry_encoder_kwargs
        ).to(device)

    if conditioning_encoder is not None:
        conditioning_encoder = geometry.encoder_dict[conditioning_encoder](
            c_dim=c_dim, dim=input_dim, **geometry_encoder_kwargs
        ).to(device)

    if vae_encoder is not None:
        vae_encoder = models.vae_encoder_dict[vae_encoder](
            img_size=img_size, c_dim=c_dim, z_dim=z_dim, **vae_encoder_kwargs
        ).to(device)

    p0_z = get_prior_z(cfg, device)

    generator = models.TextureNetwork(
        decoder, geometry_encoder, conditioning_encoder, encoder, vae_encoder, p0_z,
        white_bg, local_geo, cfg['model']['encoder'], combined,
        pc_subsampling, cond_subsampling, texfield_subsampling, vis_savefeatures_dir
    )

    # Create discriminator
    discriminator = models.discriminator_dict[discriminator](
        geometry_encoder,
        img_size=img_size, **discriminator_kwargs
    ).to(device)

    # Output dict
    models_out = {
        'generator': generator,
        'discriminator': discriminator,
    }

    return models_out


def get_optimizers(models, cfg):
    model_g = models['generator']
    model_d = models['discriminator']

    lr_g = cfg['training']['lr_g']
    lr_d = cfg['training']['lr_d']
    # optimizer_g = optim.RMSprop(model_g.parameters(), lr=lr_g)
    # optimizer_d = optim.RMSprop(model_d.parameters(), lr=lr_d)

    optimizer_g = optim.RMSprop(model_g.parameters(), lr=lr_g, weight_decay=1E-5)
    optimizer_d = optim.RMSprop(model_d.parameters(), lr=lr_d, weight_decay=1E-5)


    optimizers = {
        'generator': optimizer_g,
        'discriminator': optimizer_d,
    }
    return optimizers


def get_dataset(mode, cfg, input_sampling=True):
    # Config
    path_shapes = cfg['data']['path_shapes']
    img_size = cfg['data']['img_size']
    pc_subsampling = cfg['training']['pc_subsampling']
    cond_subsampling = cfg['training']['cond_subsampling']
    texfield_subsampling = cfg['training']['texfield_subsampling']
    pcl_knn = cfg['data']['pcl_knn']

    if mode == 'test_vis':
        if 'query_dir' in cfg['generation']:
            query_dir = cfg['generation']['query_dir']
        else:
            query_dir = 'visualize/image'

        if 'cond_dir' in cfg['generation']:
            cond_dir = cfg['generation']['cond_dir']
        else:
            cond_dir = 'input_image'

        if 'query_view' in cfg['generation']:
            query_view = cfg['generation']['query_view']
            qrandview = False
        else:
            query_view = None
            qrandview = True

        if 'cond_view' in cfg['generation']:
            cond_view = cfg['generation']['cond_view']
            crandview = False
        else:
            cond_view = None
            crandview = True

        if 'queryiteration' in cfg['generation']:
            queryiteration = cfg['generation']['queryiteration']
        else:
            queryiteration = False


    # Fields
    transform_img = transforms.Compose([
        data.ResizeImage((img_size, img_size), order=0),
    ])

    #breakpoint()
    transform_img_input = transforms.Compose([
        data.ResizeImage((img_size, img_size), order=0),
    ])

    # transform_depth = torchvision.transforms.Compose([
    #     data.ImageToDepthValue(),
    #     data.ResizeImage((img_size, img_size), order=0),
    # ])

    pcl_transform = [data.SubsamplePointcloud(pc_subsampling, False)]
    cond_transform = [data.SubsamplePointcloud(cond_subsampling, False)]
    texfield_transform = [data.SubsamplePointcloud(texfield_subsampling, True)]

    # if pcl_knn is not None:
        # pcl_transform += [data.ComputeKNNPointcloud(pcl_knn)]

    pcl_transform = transforms.Compose(pcl_transform)
    cond_transform = transforms.Compose(cond_transform)
    texfield_transform = transforms.Compose(texfield_transform)

    affine_transform = None #transforms.Compose([data.AffineTransform()])

    if mode == 'train':
        fields = {
            '2d': data.NOCSTextureField(
                'image', None, texfield_transform,'png',
                'png', random_view=True, affine_transform=affine_transform),
            'pointcloud': data.PointCloudField('pointcloud.npz', pcl_transform),
            'condition': data.NOCSConditionalImagesField('input_image',
                None, cond_transform, 'png', 'png', random_view=True, affine_transform=affine_transform), # changed 'jpg' to 'png'
        }
        mode_ = 'train'

    elif mode == 'val_eval':
        fields = {
            '2d': data.NOCSTextureField(
                'image', None,
                transforms.Compose([data.SubsamplePointcloud(texfield_subsampling, False)]),
                'png',
                'png', random_view=True, affine_transform=affine_transform),
            'pointcloud': data.PointCloudField('pointcloud.npz', pcl_transform),
            'condition': data.NOCSConditionalImagesField('input_image',
                None, cond_transform, 'png', 'png', affine_transform=affine_transform),  # changed 'jpg' to 'png'
        }
        mode_ = 'val'

    elif mode == 'val_vis':
        mode_ = 'val'
        fields = {
            '2d': data.NOCSTextureVisualizeField(
                'image',
                transform_img, 'png',
                'png', random_view=True
                ),
            'pointcloud': data.PointCloudField('pointcloud.npz', pcl_transform),
            'condition': data.NOCSConditionalImagesField('input_image',
                None, cond_transform, 'png', 'png', random_view=True),  # changed 'jpg' to 'png'
        }

    elif mode == 'test_eval':
        mode_ = 'test'
        fields = {
            '2d': data.NOCSTextureVisualizeField(
                'visualize/image',
                transform_img, 'png',
                'png', mode_, random_view=True
                ),
            'pointcloud': data.PointCloudField('pointcloud.npz', pcl_transform),
            'condition': data.NOCSConditionalImagesField('input_image',
                None, cond_transform, 'png', 'png', random_view=input_sampling),
            'idx': data.IndexField(),
        }

    elif mode == 'test_vis':
        mode_ = 'test'

        if queryiteration:
            fields = {
                '2d': data.NOCSTextureField(
                    query_dir, None, texfield_transform, 'png',
                    'png', random_view=qrandview, query_view=query_view, queryiteration=queryiteration),
                'pointcloud': data.PointCloudField('pointcloud.npz', pcl_transform),
                'condition': data.NOCSConditionalImagesField(cond_dir,
                                                             transform_img_input, cond_transform, 'png', 'png', random_view=True,
                                                             cond_view=cond_view),
                'idx': data.IndexField(),
            }
            # fields = {
            #     '2d': data.NOCSTextureField(
            #         query_dir, None, texfield_transform, 'png',
            #         'png', random_view=qrandview, query_view=query_view, queryiteration=queryiteration),
            #     'pointcloud': data.PointCloudField('pointcloud.npz', pcl_transform),
            #     'condition': data.NOCSConditionalImagesField(cond_dir,
            #                                                  None, cond_transform, 'png', 'png', random_view=crandview,
            #                                                  cond_view=cond_view),
            #     'idx': data.IndexField(),
            # }
        else:
            fields = {
                '2d': data.NOCSTextureVisualizeField(
                    'image',
                    transform_img, 'png',
                    'png', mode_, random_view=True
                    ),
                'pointcloud': data.PointCloudField('pointcloud.npz', pcl_transform),
                'condition': data.NOCSConditionalImagesField('input_image',
                    None, cond_transform, 'png', 'png', random_view=input_sampling),
                'idx': data.IndexField(),
            }

    else:
        print('Invalid data loading mode')

    # Dataset
    if cfg['data']['shapes_multiclass']:
        ds_shapes = data.Shapes3dDataset(
            path_shapes, fields, split=mode_, no_except=True,
        )
    else:
        ds_shapes = data.Shapes3dClassDataset(
            path_shapes, fields, split=mode_, no_except=False,
        )

    if mode_ == 'val' or mode_ == 'test':
        ds = ds_shapes
    else:
        ds = data.CombinedDataset([ds_shapes, ds_shapes])

    return ds


def get_dataloader(mode, cfg):
    # Config
    batch_size = cfg['training']['batch_size']
    with_shuffle = cfg['data']['with_shuffle']

    ds_shapes = get_dataset(mode, cfg)
    #multithreading is generating errors, so set num_workers from 12 to 0:
    data_loader = torch.utils.data.DataLoader(
        ds_shapes, batch_size=batch_size, num_workers=0, shuffle=with_shuffle)
        #gcollate_fn=data.collate_remove_none)

    return data_loader


def get_meshloader(mode, cfg):
    # Config

    path_meshes = cfg['data']['path_meshes']

    batch_size = cfg['training']['batch_size']

    fields = {
        'meshes': data.MeshField('mesh'),
    }

    ds_shapes = data.Shapes3dClassDataset(
        path_meshes, fields, split=None, no_except=True,
    )

    data_loader = torch.utils.data.DataLoader(
        ds_shapes, batch_size=batch_size, num_workers=12, shuffle=True)
        # collate_fn=data.collate_remove_none)

    return data_loader


def get_trainer(models, optimizers, cfg, device=None):
    out_dir = cfg['training']['out_dir']

    print_every = cfg['training']['print_every']
    visualize_every = cfg['training']['visualize_every']
    checkpoint_every = cfg['training']['checkpoint_every']
    validate_every = cfg['training']['validate_every']
    backup_every = cfg['training']['backup_every']

    model_selection_metric = cfg['training']['model_selection_metric']
    model_selection_mode = cfg['training']['model_selection_mode']

    ma_beta = cfg['training']['moving_average_beta']
    multi_gpu = cfg['training']['multi_gpu']
    gp_reg = cfg['training']['gradient_penalties_reg']
    w_pix = cfg['training']['weight_pixelloss']
    w_gan = cfg['training']['weight_ganloss']
    w_vae = cfg['training']['weight_vaeloss']
    experiment = cfg['training']['experiment']
    model_url = cfg['model']['model_url']
    trainer = training.Trainer(
        models['generator'], models['discriminator'],
        optimizers['generator'], optimizers['discriminator'],
        ma_beta=ma_beta,
        gp_reg=gp_reg,
        w_pix=w_pix, w_gan=w_gan, w_vae=w_vae,
        multi_gpu=multi_gpu,
        experiment=experiment,
        out_dir=out_dir,
        model_selection_metric=model_selection_metric,
        model_selection_mode=model_selection_mode,
        print_every=print_every,
        visualize_every=visualize_every,
        checkpoint_every=checkpoint_every,
        backup_every=backup_every,
        validate_every=validate_every,
        device=device,
        model_url=model_url
    )

    return trainer


def get_generator(model, cfg, device, **kwargs):

    generator = generation.Generator3D(
        model,
        device=device,
    cfg=cfg)
    return generator


def get_prior_z(cfg, device, **kwargs):
    z_dim = cfg['model']['z_dim']
    p0_z = dist.Normal(
        torch.zeros(z_dim, device=device),
        torch.ones(z_dim, device=device)
    )

    return p0_z
