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
            idx_img = random.randint(0, len(files)-1)
        else:
            idx_img = 0
        filename = files[idx_img]

        image = imageio.imread(filename, **self.imageio_kwargs)
        image = np.asarray(image)

        if len(image.shape) == 2:
            image = image.reshape(image.shape[0], image.shape[1], 1)
            #image = np.concatenate([image, image, image], dim=2)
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
                 imageio_kwargs=dict()):
        self.folder_name = folder_name
        self.transform_texture = transform_texture
        self.transform_nocs = transform_nocs
        self.extension_texture = extension_texture
        self.extension_nocs = extension_nocs
        self.random_view = random_view
        self.imageio_kwargs = dict()

    def load(self, model_path, idx):
        folder_img = os.path.join(model_path, self.folder_name)
        files_texture = glob.glob(os.path.join(folder_img, '*_texture.%s' % self.extension_texture))
        files_texture.sort()
        files_nocs = glob.glob(os.path.join(folder_img, '*_nocs.%s' % self.extension_nocs))
        files_nocs.sort()

        if self.random_view:
            object_id = model_path.split('/')[-1]
            random.seed(object_id)
            idx_img = random.randint(0, len(files_texture)-1)

        filename_texture = files_texture[idx_img]
        filename_nocs = files_nocs[idx_img]

        texture = imageio.imread(filename_texture, **self.imageio_kwargs)
        texture = np.asarray(texture)
        if texture.shape[2] == 4:
            texture = texture[:,:,:3]

        nocs_map = imageio.imread(filename_nocs, **self.imageio_kwargs)
        nocs_map = np.asarray(nocs_map)
        if nocs_map.shape[2] == 4:
            nocs_map = nocs_map[:,:,:3]

        if texture.dtype == np.uint8:
            texture = texture.astype(np.float32) / 255
        else:
            texture = texture.astype(np.float32)

        if self.transform_texture is not None:
            texture = self.transform_texture(texture)

        # Converts NOCS Map to pointcloud with color values being the texture
        nocs = ds.NOCSMap(nocs_map, texture, RemoveBackground=True)

        texture = texture.transpose(2, 0, 1)

        #transpose NOCS PC
        temp_data = {None: nocs.Points.transpose(1, 0),
                    'normals': nocs.Colors.transpose(1, 0)}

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

        data = {
            None: points.T,
            'normals': normals.T,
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
        self.folder_name_img = folder_name_img
        self.folder_name_depth = folder_name_depth
        self.transform_depth = transform_depth
        self.transform_img = transform_img
        self.extension_img = extension_img
        self.extension_depth = extension_depth
        self.random_view = random_view
        self.with_camera = with_camera
        self.imageio_kwargs = dict()

    def load(self, model_path, idx):
        folder_img = os.path.join(model_path, self.folder_name_img)
        files_img = glob.glob(os.path.join(folder_img, '*.%s' % self.extension_img))
        files_img.sort()
        folder_depth = os.path.join(model_path, self.folder_name_depth)
        files_depth = glob.glob(os.path.join(folder_depth, '*.%s' % self.extension_depth))
        files_depth.sort()
        if self.random_view:
            idx_img = random.randint(0, len(files_img)-1)
        else:
            idx_img = 0
        
        image_all = []
        depth_all = []
        Rt = []
        K = []
        camera_file = os.path.join(folder_depth, 'cameras.npz')
        camera_dict = np.load(camera_file)

        for i in range(len(files_img)):
            filename_img = files_img[i]
            filename_depth = files_depth[i]

            image = imageio.imread(filename_img, **self.imageio_kwargs)
            image = np.asarray(image)
            
            if image.shape[2] == 4:
                image = image[:,:,:3]

            depth = imageio.imread(filename_depth, **self.imageio_kwargs)

            depth = np.asarray(depth)
            
            if image.dtype == np.uint8:
                image = image.astype(np.float32) / 255
            else:
                image = image.astype(np.float32)

            if self.transform_img is not None:
                image = self.transform_img(image)

            if self.transform_depth is not None:
                depth = self.transform_depth(depth)

            image = image.transpose(2, 0, 1)
            depth = depth.transpose(2, 0, 1)
            image_all.append(image)
            depth_all.append(depth)

            camera_file = os.path.join(folder_depth, 'cameras.npz')
            camera_dict = np.load(camera_file)
            Rt.append(camera_dict['world_mat_%d' % i].astype(np.float32))
            K.append(camera_dict['camera_mat_%d' % i].astype(np.float32))

        data = {
            'img': np.stack(image_all),
            'depth': np.stack(depth_all)
            }

        data['world_mat'] = np.stack(Rt)
        data['camera_mat'] = np.stack(K)

        return data

# Image field
class DepthImageField(Field):
    def __init__(self, folder_name_img, folder_name_depth, transform_img=None, transform_depth=None,
                 extension_img='jpg', extension_depth='exr', random_view=True,
                 with_camera=False,
                 imageio_kwargs=dict()):
        self.folder_name_img = folder_name_img
        self.folder_name_depth = folder_name_depth
        self.transform_depth = transform_depth
        self.transform_img = transform_img
        self.extension_img = extension_img
        self.extension_depth = extension_depth
        self.random_view = random_view
        self.with_camera = with_camera
        self.imageio_kwargs = dict()

    def load(self, model_path, idx):
        folder_img = os.path.join(model_path, self.folder_name_img)
        files_img = glob.glob(os.path.join(folder_img, '*.%s' % self.extension_img))
        files_img.sort()
        folder_depth = os.path.join(model_path, self.folder_name_depth)
        files_depth = glob.glob(os.path.join(folder_depth, '*.%s' % self.extension_depth))
        files_depth.sort()
        if self.random_view:
            idx_img = random.randint(0, len(files_img)-1)
        else:
            idx_img = 0

        filename_img = files_img[idx_img]
        filename_depth = files_depth[idx_img]

        image = imageio.imread(filename_img, **self.imageio_kwargs)
        image = np.asarray(image)
        if image.shape[2] == 4:
            image = image[:,:,:3]

        depth = imageio.imread(filename_depth, **self.imageio_kwargs)

        depth = np.asarray(depth)
        
        if image.dtype == np.uint8:
            image = image.astype(np.float32) / 255
        else:
            image = image.astype(np.float32)

        if self.transform_img is not None:
            image = self.transform_img(image)

        if self.transform_depth is not None:
            depth = self.transform_depth(depth)

        image = image.transpose(2, 0, 1)
        #TODO adapt depth transpose
        depth = depth.transpose(2, 0, 1)

        data = {
            'img': image,
            'depth': depth
            }

        if self.with_camera:
            camera_file = os.path.join(folder_depth, 'cameras.npz')
            camera_dict = np.load(camera_file)
            Rt = camera_dict['world_mat_%d' % idx_img].astype(np.float32)
            K = camera_dict['camera_mat_%d' % idx_img].astype(np.float32)
            data['world_mat'] = Rt
            data['camera_mat'] = K

        return data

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
                 imageio_kwargs=dict()):
        self.folder_name = folder_name
        self.transform_texture = transform_texture
        self.transform_nocs = transform_nocs
        self.extension_texture = extension_texture
        self.extension_nocs = extension_nocs
        self.random_view = random_view
        self.imageio_kwargs = dict()

    def load(self, model_path, idx):
        folder_img = os.path.join(model_path, self.folder_name)
        files_texture = glob.glob(os.path.join(folder_img, '*_texture.%s' % self.extension_texture))
        files_texture.sort()
        files_nocs = glob.glob(os.path.join(folder_img, '*_nocs.%s' % self.extension_nocs))
        files_nocs.sort()
        files_normal = glob.glob(os.path.join(folder_img, '*_normal.%s' % self.extension_nocs))
        files_normal.sort()

        object_id = model_path.split('/')[-1]

        # why random views?
        if self.random_view:
            idx_img = random.randint(0, len(files_texture)-1)
        else:
            idx_img = 0

        filename_texture = files_texture[idx_img]
        filename_nocs = files_nocs[idx_img]
        filename_normal = files_normal[idx_img]

        texture = imageio.imread(filename_texture, **self.imageio_kwargs)
        texture = np.asarray(texture)
        if texture.shape[2] == 4:
            texture = texture[:,:,:3]

        nocs_map = imageio.imread(filename_nocs, **self.imageio_kwargs)
        nocs_map = np.asarray(nocs_map)
        if nocs_map.shape[2] == 4:
            nocs_map = nocs_map[:,:,:3]

        normals = imageio.imread(filename_normal, **self.imageio_kwargs)
        normals = np.asarray(normals)
        if len(normals.shape) == 2:
            temp = np.zeros(nocs_map.shape)
            temp[:,:,0] = normals
            temp[:,:,1] = normals
            temp[:,:,2] = normals
            normals = temp

        elif normals.shape[2] == 4:
                normals = normals[:,:,:3]

        # Converts NOCS Map to pointcloud with color values being the surface normals
        if self.transform_nocs is not None:
            remove_background = True
        else:
            remove_background = False

        if self.transform_texture is not None:
            texture = self.transform_texture(texture)
            nocs_map = self.transform_texture(nocs_map)
            normals = self.transform_texture(normals)

        nocs = ds.NOCSMap(nocs_map, normals, RemoveBackground=remove_background)
        '''DEBUG'''
        # print("Debugger = ",nocs.ValidIdx[0].shape, nocs.ValidIdx[1].shape, nocs.Points.shape)
        nocs_indices = np.zeros(nocs.ValidIdx[0].shape)
        index = 0
        for i,j in zip(nocs.ValidIdx[0],nocs.ValidIdx[1]):
            nocs_indices[index] = i * nocs_map.shape[0] + j
            index += 1
        np.random.shuffle(nocs_indices)
        '''END'''

        # HACK: Same step but to get pc -> texture mapping
        _nocs = ds.NOCSMap(nocs_map, texture, RemoveBackground=remove_background)

        if texture.dtype == np.uint8:
            texture = texture.astype(np.float32) / 255
        else:
            texture = texture.astype(np.float32)

        mask = (texture != [0,0,0]).astype("float")
        texture = texture.transpose(2, 0, 1)
        mask = mask.transpose(2, 0, 1)
        #transpose NOCS PC
        nocs_pc = nocs.Points.transpose(1, 0)
        nocs_normals = nocs.Colors.transpose(1, 0)
        nocs_texture = _nocs.Colors.transpose(1, 0)

        # Ignore: Values in the image are from range [0...255], thus dividing by 255.
        #nocs_pc /= 255
        #nocs_normals /= 255

        #transpose NOCS PC
        temp_data = {None: nocs_pc,
                    'normals': nocs_normals,
                    'texture': nocs_texture}

        if self.transform_nocs is not None:
            temp_data = self.transform_nocs(temp_data)

        data = {
            'img': temp_data['texture'],
            'mask': mask,
            'nocs_points': temp_data[None],
            'nocs_normals': temp_data['normals'],
            'nocs_fg_indices': nocs_indices,
            'obj_names':object_id
            }

        return data

    def check_complete(self, files):
        complete = (self.folder_name in files)
        # TODO: check camera
        return complete

class NOCSTextureVisualizeField(Field):
    def __init__(self, folder_name,transform_texture=None, extension_texture='png',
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
        
        texture_all = []
        mask_all = []
        nocs_all = []
        normal_all = []
        nocs_indices_all = []
        # _ids = [i for i in range(len(files_texture))]
        # random.shuffle(_ids)
        if self.mode == "test":
            _ids = [i for i in range(len(files_texture))]
        else:
            _ids = [2]

        for i in _ids:
            filename_texture = files_texture[i]
            filename_nocs = files_nocs[i]
            filename_normal = files_normal[i]

            texture = imageio.imread(filename_texture, **self.imageio_kwargs)
            texture = np.asarray(texture)
            if texture.shape[2] == 4:
                texture = texture[:,:,:3]

            nocs_map = imageio.imread(filename_nocs, **self.imageio_kwargs)
            nocs_map = np.asarray(nocs_map)
            if nocs_map.shape[2] == 4:
                nocs_map = nocs_map[:,:,:3]

            normals = imageio.imread(filename_normal, **self.imageio_kwargs)
            normals = np.asarray(normals)
            if len(normals.shape) == 2:
                temp = np.zeros(nocs_map.shape)
                temp[:,:,0] = normals
                temp[:,:,1] = normals
                temp[:,:,2] = normals
                normals = temp

            elif normals.shape[2] == 4:
                normals = normals[:,:,:3]

            if texture.dtype == np.uint8:
                texture = texture.astype(np.float32) / 255
            else:
                texture = texture.astype(np.float32)

            if self.transform_texture is not None:
                texture = self.transform_texture(texture)
                nocs_map = self.transform_texture(nocs_map)
                normals = self.transform_texture(normals)

            # Converts NOCS Map to pointcloud with color values being the surface normals
            nocs = ds.NOCSMap(nocs_map, normals, RemoveBackground=False)
            '''DEBUG'''
            # print("Debugger = ",nocs.ValidIdx[0].shape, nocs.ValidIdx[1].shape, nocs.Points.shape)
            nocs_indices = np.zeros(nocs.ValidIdx[0].shape)
            index = 0
            for i,j in zip(nocs.ValidIdx[0],nocs.ValidIdx[1]):
                nocs_indices[index] = i * nocs_map.shape[0] + j
                index += 1
            np.random.shuffle(nocs_indices)
            '''END'''

            mask = (texture != [0,0,0]).astype("float")
            texture = texture.transpose(2, 0, 1)
            mask = mask.transpose(2, 0, 1)
            #transpose NOCS PC
            nocs_pc = nocs.Points.transpose(1, 0)
            nocs_normals = nocs.Colors.transpose(1, 0)

            # Ignore: Values in the image are from range [0...255], thus dividing by 255.
            #nocs_pc /= 255
            #nocs_normals /= 255

            texture_all.append(texture)
            mask_all.append(mask)
            nocs_all.append(nocs_pc)
            normal_all.append(nocs_normals)
            nocs_indices_all.append(nocs_indices)

        data = {
            'img': np.stack(texture_all),
            'mask': np.stack(mask_all),
            'nocs_points': np.stack(nocs_all),
            'nocs_normals': np.stack(normal_all),
            'nocs_fg_indices': np.stack(nocs_indices_all),
            }

        return data
