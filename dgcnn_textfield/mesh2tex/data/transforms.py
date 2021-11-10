import numpy as np
from skimage.transform import resize
from scipy.spatial import cKDTree as KDTree
import open3d as o3d
import copy

class PointcloudNoise(object):
    def __init__(self, stddev):
        self.stddev = stddev

    def __call__(self, data):
        data_out = data.copy()
        points = data[None]
        noise = self.stddev * np.random.randn(*points.shape)
        noise = noise.astype(np.float32)
        data_out[None] = points + noise
        return data_out


class AffineTransform(object):
    def __init__(self):
        pass
    def __call__(self, data):
        pointcloud = o3d.geometry.PointCloud()
        pointcloud.points = o3d.utility.Vector3dVector(data.T)
        pointcloud.translate(-1*pointcloud.get_center())
        R = pointcloud.get_rotation_matrix_from_xyz((0, np.pi / 2, np.pi / 2))
        pointcloud.rotate(R, center=(0, 0, 0))
        pointcloud.scale(2.7, center=pointcloud.get_center())
        return np.asarray(pointcloud.points).T

class SubsamplePointcloud(object):
    def __init__(self, N, isNonUniformSampling=True):
        self.N = N
        self.isNonUniformSampling = False

    def __call__(self, data):
        data_out = data.copy()
        points = data[None]
        normals = data['normals']

        if 'texture' in data and self.isNonUniformSampling:
            residual = np.abs(data_out['texture'] - data_out['pretrained'])
            residual = (residual[0,:]+residual[1,:]+residual[2,:])/3
            # residual /= (np.max(residual) + 0.0001)
            sizeN = 2048*4
            if sizeN*2 >= residual.shape[0]:
                sizeN = residual.shape[0] // 2
            ind = residual.argsort()
            ind = np.hstack([ind[:sizeN],ind[-sizeN:]])
            # ind = ind[-N:]
            points = points[:,ind]
            normals = normals[:,ind]
            data['texture'] = data['texture'][:, ind]
            data_out['pretrained'] = data['pretrained'][:, ind]
            data_out['feat_heatmap'] = data['feat_heatmap'][:, ind]
            data_out['eucld_heatmap'] = data['eucld_heatmap'][:, ind]


        # np.random.seed(self.N)
        if self.N > points.shape[1]:
            indices = np.random.randint(points.shape[1], size=self.N)
        else:
            indices = np.random.default_rng().choice(points.shape[1], size=self.N, replace=False)

        data_out[None] = points[:, indices]
        data_out['normals'] = normals[:, indices]

        if 'texture' in data:
            data_out['texture'] = data['texture'][:, indices]

        if 'pretrained' in data:
            data_out['pretrained'] = data['pretrained'][:, indices]

        if 'feat_heatmap' in data:
            data_out['feat_heatmap'] = data['feat_heatmap'][:, indices]

        if 'eucld_heatmap' in data:
            data_out['eucld_heatmap'] = data['eucld_heatmap'][:, indices]

        return data_out


class ComputeKNNPointcloud(object):
    def __init__(self, K):
        self.K = K

    def __call__(self, data):
        data_out = data.copy()
        points = data[None]
        kdtree = KDTree(points.T)
        knn_idx = kdtree.query(points.T, k=self.K)[1]
        knn_idx = knn_idx.T

        data_out['knn_idx'] = knn_idx

        return data_out


class ImageToGrayscale(object):
    def __call__(self, img):
        r, g, b = img[..., 0:1], img[..., 1:2], img[..., 2:3]
        out = 0.2990 * r + 0.5870 * g + 0.1140 * b
        return out


class ImageToDepthValue(object):
    def __call__(self, img):    
        return img[..., :1]


class ResizeImage(object):
    def __init__(self, size, order=1):
        self.size = size
        self.order = order

    def __call__(self, img):
        img_out = resize(img, self.size, order=self.order,
                         clip=False, mode='constant', preserve_range=False,
                         anti_aliasing=False)
        if img.dtype == 'uint8':
            img_out = (img_out * 255).astype(img.dtype)
        else:
            img_out = img_out.astype(img.dtype)

        return img_out
