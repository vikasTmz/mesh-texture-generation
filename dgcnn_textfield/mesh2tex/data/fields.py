import os
import glob
import random
import numpy as np
import trimesh
import imageio
from mesh2tex.data.core import Field

from tk3dv.nocstools import datastructures as ds

# Make sure loading xlr works
imageio.plugins.freeimage.download()


# Basic index field
class IndexField(Field):
    def load(self, model_path, idx):
        return idx

    def check_complete(self, files):
        return True


class MeshField(Field):
    def __init__(self, folder_name, transform=None):
        self.folder_name = folder_name
        self.transform = transform

    def load(self, model_path, idx):
        folder_path = os.path.join(model_path, self.folder_name)
        file_path = os.path.join(folder_path, 'model.off')
        mesh = trimesh.load(file_path, process=False)
        if self.transform is not None:
            mesh = self.transform(mesh)

        data = {
            'vertices': np.array(mesh.vertices),
            'faces': np.array(mesh.faces),
        }

        return data

    def check_complete(self, files):
        complete = (self.folder_name in files)
        return complete


# Image field
class ImagesField(Field):
    def __init__(self, folder_name, transform=None,
                 extension='jpg', random_view=True,
                 imageio_kwargs=dict()):
        self.folder_name = folder_name
        self.transform = transform
        self.extension = extension
        self.random_view = random_view
        self.imageio_kwargs = dict()

    def load(self, model_path, idx):
        folder = os.path.join(model_path, self.folder_name)
        files = glob.glob(os.path.join(folder, '*_texture.%s' % self.extension))
        files.sort()
        if self.random_view:
            idx_img = random.randint(0, len(files) - 1)
        else:
            idx_img = 0
        filename = files[idx_img]

        image = imageio.imread(filename, **self.imageio_kwargs)
        image = np.asarray(image)

        if len(image.shape) == 2:
            image = image.reshape(image.shape[0], image.shape[1], 1)
            # image = np.concatenate([image, image, image], dim=2)
            image = np.concatenate([image, image, image], axis=2)

        if image.shape[2] == 4:
            image = image[:, :, :3]

        if image.dtype == np.uint8:
            image = image.astype(np.float32) / 255
        else:
            image = image.astype(np.float32)

        if self.transform is not None:
            image = self.transform(image)
        image = image.transpose(2, 0, 1)
        data = {
            None: image
        }

        return data

    def check_complete(self, files):
        complete = (self.folder_name in files)
        # TODO: check camera
        return complete


# Image field
class NOCSConditionalImagesField(Field):
    def __init__(self, folder_name, transform_texture=None, transform_nocs=None,
                 extension_texture='jpg', extension_nocs='png', random_view=True,
                 cond_view=None, imageio_kwargs=dict(), affine_transform=None):
        self.folder_name = folder_name
        self.transform_texture = transform_texture
        self.transform_nocs = transform_nocs
        self.extension_texture = extension_texture
        self.extension_nocs = extension_nocs
        self.random_view = random_view
        self.imageio_kwargs = dict()
        self.cond_view = cond_view
        self.affine_transform = affine_transform

    def load(self, model_path, idx):
        folder_img = os.path.join(model_path, self.folder_name)
        files_texture = glob.glob(os.path.join(folder_img, '*_texture.%s' % self.extension_texture))
        files_texture.sort()
        files_nocs = glob.glob(os.path.join(folder_img, '*_nocs.%s' % self.extension_nocs))
        files_nocs.sort()

        if self.random_view:
            object_id = model_path.split('/')[-1]
            random.seed(object_id)
            idx_img = random.randint(0, len(files_texture) - 1)
        elif self.cond_view is not None:
            idx_img = self.cond_view

        filename_texture = files_texture[idx_img]
        filename_nocs = files_nocs[idx_img]

        texture = imageio.imread(filename_texture, **self.imageio_kwargs)
        texture = np.asarray(texture)
        if texture.shape[2] == 4:
            texture = texture[:, :, :3]

        nocs_map = imageio.imread(filename_nocs, **self.imageio_kwargs)
        nocs_map = np.asarray(nocs_map)
        if nocs_map.shape[2] == 4:
            nocs_map = nocs_map[:, :, :3]

        if texture.dtype == np.uint8:
            texture = texture.astype(np.float32) / 255
        else:
            texture = texture.astype(np.float32)

        #breakpoint()
        if self.transform_texture is not None:
            texture = self.transform_texture(texture)

        ### TEMP !!! \\\
        # if self.transform_texture is not None:
        #     nocs_map = self.transform_texture(nocs_map)
        ### ///

        # Converts NOCS Map to pointcloud with color values being the texture
        # ValidIdx = np.where(np.all(nocs_map!=[0,0,0], axis=-1))
        nocs = ds.NOCSMap(nocs_map, texture * 255, RemoveBackground=True)

        texture = texture.transpose(2, 0, 1)

        # transpose NOCS PC
        temp_data = {None: nocs.Points.transpose(1, 0),
                     'normals': nocs.Colors.transpose(1, 0),
                     'img':texture}

        if self.transform_nocs is not None:
            temp_data = self.transform_nocs(temp_data)

        data = {
            'img': texture,
            'nocs_points': temp_data[None],
            'nocs_colors': temp_data['normals']
        }

        return data

    def check_complete(self, files):
        complete = (self.folder_name in files)
        # TODO: check camera
        return complete


# 3D Fields
class PointCloudField(Field):
    def __init__(self, file_name, transform=None, with_transforms=False):
        self.file_name = file_name
        self.transform = transform
        self.with_transforms = with_transforms

    def load(self, model_path, idx):
        file_path = os.path.join(model_path, self.file_name)

        pointcloud_dict = np.load(file_path)

        points = pointcloud_dict['points'].astype(np.float32)
        normals = pointcloud_dict['normals'].astype(np.float32)
        pretrained = pointcloud_dict['pretrained'].astype(np.float32)
        feat_heatmap = pointcloud_dict['feat_heatmap'].astype(np.float32)
        eucld_heatmap = pointcloud_dict['eucld_heatmap'].astype(np.float32)

        data = {
            None: points.T,
            'normals': normals.T,
            'pretrained': pretrained.T,
            'feat_heatmap': feat_heatmap.T,
            'eucld_heatmap': eucld_heatmap.T
        }

        if self.with_transforms:
            data['loc'] = pointcloud_dict['loc'].astype(np.float32)
            data['scale'] = pointcloud_dict['scale'].astype(np.float32)

        if self.transform is not None:
            data = self.transform(data)

        return data

    def check_complete(self, files):
        complete = (self.file_name in files)
        return complete


class DepthImageVisualizeField(Field):
    def __init__(self, folder_name_img, folder_name_depth, transform_img=None, transform_depth=None,
                 extension_img='jpg', extension_depth='exr', random_view=True,
                 with_camera=False,
                 imageio_kwargs=dict()):
        pass
    def load(self, model_path, idx):
        return None


# Image field
class DepthImageField(Field):
    def __init__(self, folder_name_img, folder_name_depth, transform_img=None, transform_depth=None,
                 extension_img='jpg', extension_depth='exr', random_view=True,
                 with_camera=False,
                 imageio_kwargs=dict()):
        pass
    def load(self, model_path, idx):
     
        return None

    def check_complete(self, files):
        complete = (self.folder_name_img in files)
        # TODO: check camera
        return complete


class NOCSTextureField(Field):
    """
        Loads data that will be fed to TextureField: this will replace the need
        for depth map.

        Data: NOCS Map -> NOCS PC, Normal Map -> NOCS Normals, Texture Map
    """

    def __init__(self, folder_name, transform_texture=None, transform_nocs=None,
                 extension_texture='png', extension_nocs='png', random_view=True,
                 query_view=None, queryiteration=False, imageio_kwargs=dict(), affine_transform=None):
        self.folder_name = folder_name
        self.transform_texture = transform_texture
        self.transform_nocs = transform_nocs
        self.extension_texture = extension_texture
        self.extension_nocs = extension_nocs
        self.random_view = random_view
        self.imageio_kwargs = dict()
        self.query_view = query_view
        self.queryiteration = queryiteration
        self.affine_transform = affine_transform

    def load(self, model_path, idx):
        folder_img = os.path.join(model_path, self.folder_name)
        files_texture = glob.glob(os.path.join(folder_img, '*_texture.%s' % self.extension_texture))
        files_texture.sort()
        files_nocs = glob.glob(os.path.join(folder_img, '*_nocs.%s' % self.extension_nocs))
        files_nocs.sort()
        files_normal = glob.glob(os.path.join(folder_img, '*_normal.%s' % self.extension_nocs))
        files_normal.sort()
        files_pretrained = glob.glob(os.path.join(folder_img, '*_pretrained.%s' % self.extension_nocs))
        files_pretrained.sort()
        files_feat_heatmap = glob.glob(os.path.join(folder_img, '*_feat_heatmap.%s' % self.extension_nocs))
        files_feat_heatmap.sort()
        files_eucld_heatmap = glob.glob(os.path.join(folder_img, '*_eucld_heatmap.%s' % self.extension_nocs))
        files_eucld_heatmap.sort()

        # why random views?
        if self.random_view:
            idx_img = random.randint(0, len(files_texture) - 1)
        elif self.query_view is not None:
            idx_img = self.query_view

        filename_texture = files_texture[idx_img]
        filename_nocs = files_nocs[idx_img]
        filename_normal = files_normal[idx_img]
        filename_pretrained = files_pretrained[idx_img]
        filename_feat_heatmap = files_feat_heatmap[idx_img]
        filename_eucld_heatmap = files_eucld_heatmap[idx_img]

        texture = imageio.imread(filename_texture, **self.imageio_kwargs)
        texture = np.asarray(texture)
        if texture.shape[2] == 4:
            texture = texture[:, :, :3]

        nocs_map = imageio.imread(filename_nocs, **self.imageio_kwargs)
        nocs_map = np.asarray(nocs_map)
        if nocs_map.shape[2] == 4:
            nocs_map = nocs_map[:, :, :3]

        normals = imageio.imread(filename_normal, **self.imageio_kwargs)
        normals = np.asarray(normals)
        if len(normals.shape) == 2:
            temp = np.zeros(nocs_map.shape)
            temp[:, :, 0] = normals
            temp[:, :, 1] = normals
            temp[:, :, 2] = normals
            normals = temp

        elif normals.shape[2] == 4:
            normals = normals[:, :, :3]

        pretrained = imageio.imread(filename_pretrained, **self.imageio_kwargs)
        pretrained = np.asarray(pretrained)
        if pretrained.shape[2] == 4:
            pretrained = pretrained[:, :, :3]

        feat_heatmap = imageio.imread(filename_feat_heatmap, **self.imageio_kwargs)
        feat_heatmap = np.asarray(feat_heatmap)
        if feat_heatmap.shape[2] == 4:
            feat_heatmap = feat_heatmap[:, :, :3]

        eucld_heatmap = imageio.imread(filename_eucld_heatmap, **self.imageio_kwargs)
        eucld_heatmap = np.asarray(eucld_heatmap)
        if eucld_heatmap.shape[2] == 4:
            eucld_heatmap = eucld_heatmap[:, :, :3]

        # Converts NOCS Map to pointcloud with color values being the surface normals
        if self.transform_nocs is not None:
            remove_background = True
        else:
            remove_background = False

        if self.transform_texture is not None:
            texture = self.transform_texture(texture)
            nocs_map = self.transform_texture(nocs_map)
            normals = self.transform_texture(normals)
            pretrained = self.transform_texture(pretrained)
            feat_heatmap = self.transform_texture(feat_heatmap)
            eucld_heatmap = self.transform_texture(eucld_heatmap)

        nocs = ds.NOCSMap(nocs_map, normals, RemoveBackground=remove_background)

       # transpose NOCS PC
        nocs_pc = nocs.Points.transpose(1, 0)
        nocs_normals = nocs.Colors.transpose(1, 0)
        '''
            HACK: START Same step but to get pc -> __ mapping
        '''
        _nocs = ds.NOCSMap(nocs_map, texture, RemoveBackground=remove_background)
        nocs_texture = _nocs.Colors.transpose(1, 0)

        _nocs = ds.NOCSMap(nocs_map, pretrained, RemoveBackground=remove_background)
        nocs_pretrained = _nocs.Colors.transpose(1, 0)

        _nocs = ds.NOCSMap(nocs_map, feat_heatmap, RemoveBackground=remove_background)
        nocs_feat_heatmap = _nocs.Colors.transpose(1, 0)

        _nocs = ds.NOCSMap(nocs_map, eucld_heatmap, RemoveBackground=remove_background)
        nocs_eucld_heatmap = _nocs.Colors.transpose(1, 0)
        '''
            HACK: END Same step but to get pc -> __ mapping
        '''


        if texture.dtype == np.uint8:
            texture = texture.astype(np.float32) / 255
        else:
            texture = texture.astype(np.float32)

        mask = (texture != [0, 0, 0]).astype("float")
        texture = texture.transpose(2, 0, 1)
        mask = mask.transpose(2, 0, 1)

        # transpose NOCS PC
        temp_data = {None: nocs_pc,
                     'normals': nocs_normals,
                     'texture': nocs_texture,
                     'pretrained': nocs_pretrained,
                     'feat_heatmap': nocs_feat_heatmap,
                     'eucld_heatmap': nocs_eucld_heatmap
        }

        # if using query iteration to visualize then pass all query points (in order)
        if self.transform_nocs is not None and self.queryiteration is not True:
            temp_data = self.transform_nocs(temp_data)

        data = {
            'img': temp_data['texture'],
            'mask': mask,
            'nocs_points': temp_data[None],
            'nocs_normals': temp_data['normals'],
            'nocs_pretrained': temp_data['pretrained'],
            'nocs_feat_heatmap': temp_data['feat_heatmap'],
            'nocs_eucld_heatmap': temp_data['eucld_heatmap']
        }
        # when vis w/query iteration, add texture below for printing original, gt image
        if self.queryiteration:
            data['orig_img'] = texture

        return data

    def check_complete(self, files):
        complete = (self.folder_name in files)
        # TODO: check camera
        return complete


class NOCSTextureVisualizeField(Field):
    def __init__(self, folder_name, transform_texture=None, extension_texture='png',
                 extension_nocs='png', mode=None, random_view=True,
                 imageio_kwargs=dict()):
        self.folder_name = folder_name
        self.transform_texture = transform_texture
        self.extension_texture = extension_texture
        self.extension_nocs = extension_nocs
        self.random_view = random_view
        self.mode = mode
        self.imageio_kwargs = dict()

    def load(self, model_path, idx):
        folder_img = os.path.join(model_path, self.folder_name)
        files_texture = glob.glob(os.path.join(folder_img, '*_texture.%s' % self.extension_texture))
        files_texture.sort()
        files_nocs = glob.glob(os.path.join(folder_img, '*_nocs.%s' % self.extension_nocs))
        files_nocs.sort()
        files_normal = glob.glob(os.path.join(folder_img, '*_normal.%s' % self.extension_nocs))
        files_normal.sort()
        files_pretrained = glob.glob(os.path.join(folder_img, '*_pretrained.%s' % self.extension_nocs))
        files_pretrained.sort()
        files_feat_heatmap = glob.glob(os.path.join(folder_img, '*_feat_heatmap.%s' % self.extension_nocs))
        files_feat_heatmap.sort()
        files_eucld_heatmap = glob.glob(os.path.join(folder_img, '*_eucld_heatmap.%s' % self.extension_nocs))
        files_eucld_heatmap.sort()

        texture_all = []
        mask_all = []
        nocs_all = []
        normal_all = []
        pretrained_all = []
        feat_heatmap_all = []
        eucld_heatmap_all = []

        _ids = [i for i in range(len(files_texture))]
        # random.shuffle(_ids)
        if self.mode == "test":
            _ids = [i for i in range(len(files_texture))]
        # else:
        #     _ids = [2]

        for i in _ids:
            filename_texture = files_texture[i]
            filename_nocs = files_nocs[i]
            filename_normal = files_normal[i]
            filename_pretrained = files_pretrained[i]
            filename_feat_heatmap = files_feat_heatmap[i]
            filename_eucld_heatmap = files_eucld_heatmap[i]            

            texture = imageio.imread(filename_texture, **self.imageio_kwargs)
            texture = np.asarray(texture)
            if texture.shape[2] == 4:
                texture = texture[:, :, :3]

            nocs_map = imageio.imread(filename_nocs, **self.imageio_kwargs)
            nocs_map = np.asarray(nocs_map)
            if nocs_map.shape[2] == 4:
                nocs_map = nocs_map[:, :, :3]

            normals = imageio.imread(filename_normal, **self.imageio_kwargs)
            normals = np.asarray(normals)
            if len(normals.shape) == 2:
                temp = np.zeros(nocs_map.shape)
                temp[:, :, 0] = normals
                temp[:, :, 1] = normals
                temp[:, :, 2] = normals
                normals = temp

            elif normals.shape[2] == 4:
                normals = normals[:, :, :3]

            pretrained = imageio.imread(filename_pretrained, **self.imageio_kwargs)
            pretrained = np.asarray(pretrained)
            if pretrained.shape[2] == 4:
                pretrained = pretrained[:, :, :3]

            feat_heatmap = imageio.imread(filename_feat_heatmap, **self.imageio_kwargs)
            feat_heatmap = np.asarray(feat_heatmap)
            if feat_heatmap.shape[2] == 4:
                feat_heatmap = feat_heatmap[:, :, :3]

            eucld_heatmap = imageio.imread(filename_eucld_heatmap, **self.imageio_kwargs)
            eucld_heatmap = np.asarray(eucld_heatmap)
            if eucld_heatmap.shape[2] == 4:
                eucld_heatmap = eucld_heatmap[:, :, :3]

            remove_background = False

            if texture.dtype == np.uint8:
                texture = texture.astype(np.float32) / 255
            else:
                texture = texture.astype(np.float32)

            if self.transform_texture is not None:
                texture = self.transform_texture(texture)
                nocs_map = self.transform_texture(nocs_map)
                normals = self.transform_texture(normals)
                pretrained = self.transform_texture(pretrained)
                feat_heatmap = self.transform_texture(feat_heatmap)
                eucld_heatmap = self.transform_texture(eucld_heatmap)

            # Converts NOCS Map to pointcloud with color values being the surface normals
            nocs = ds.NOCSMap(nocs_map, normals, RemoveBackground=False)

            mask = (texture != [0, 0, 0]).astype("float")
            texture = texture.transpose(2, 0, 1)
            mask = mask.transpose(2, 0, 1)
            # transpose NOCS PC
            nocs_pc = nocs.Points.transpose(1, 0)
            nocs_normals = nocs.Colors.transpose(1, 0)

            '''
                HACK: START Same step but to get pc -> __ mapping
            '''
            _nocs = ds.NOCSMap(nocs_map, pretrained, RemoveBackground=remove_background)
            nocs_pretrained = _nocs.Colors.transpose(1, 0)

            _nocs = ds.NOCSMap(nocs_map, feat_heatmap, RemoveBackground=remove_background)
            nocs_feat_heatmap = _nocs.Colors.transpose(1, 0)

            _nocs = ds.NOCSMap(nocs_map, eucld_heatmap, RemoveBackground=remove_background)
            nocs_eucld_heatmap = _nocs.Colors.transpose(1, 0)
            '''
                HACK: END Same step but to get pc -> __ mapping
            '''

            texture_all.append(texture)
            mask_all.append(mask)
            nocs_all.append(nocs_pc)
            normal_all.append(nocs_normals)
            pretrained_all.append(nocs_pretrained)
            feat_heatmap_all.append(nocs_feat_heatmap)
            eucld_heatmap_all.append(nocs_eucld_heatmap)

        data = {
            'img': np.stack(texture_all),
            'mask': np.stack(mask_all),
            'nocs_points': np.stack(nocs_all),
            'nocs_normals': np.stack(normal_all),
            'nocs_pretrained': np.stack(pretrained_all),
            'nocs_feat_heatmap': np.stack(feat_heatmap_all),
            'nocs_eucld_heatmap': np.stack(eucld_heatmap_all)
        }

        return data
