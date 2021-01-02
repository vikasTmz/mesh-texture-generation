import numpy as np
import math
import cv2
import os
import random
import string

import torch
from chamfer_distance import ChamferDistance

from depth_to_3d import depth_map_to_3d_torch 

def closest_node(node, nodes):
    nodes = np.asarray(nodes)
    deltas = nodes - node
    dist_2 = np.einsum('ij,ij->i', deltas, deltas)
    return np.argmin(dist_2)

def chamfer_distance(node, nodes):
	chamfer_dist = ChamferDistance()
	dist1, dist2, idx1, idx2 = chamfer_dist(node, nodes)
	print(dist1, dist2, idx1, idx2)

def load_partseg_file(filename):
	f = open(filename)
	annotations = {"pt":[], "label":[]}
	for line in f:
		linespt = line.split()
		color = [50, 50, 50]
		if int(float(linespt[-1])) == 11:
				color = [255, 0, 0]
		elif int(float(linespt[-1])) == 10:
				color = [0, 255, 0]
		elif int(float(linespt[-1])) == 9:
				color = [0, 0, 255]
		annotations["pt"].append([float(linespt[0]), float(linespt[1]), float(linespt[2])])
		annotations["label"].append(color)

	f.close()
	annotations["pt"] = np.asarray(annotations["pt"])
	annotations["label"] = np.asarray(annotations["label"])

	return annotations

def main():
    PATH = "../../../ShapeNet/shapenet_textfield_car/1acfbda4ce0ec524bedced414fad522f"
    annotations = load_partseg_file("../../../ShapeNet/shapenetcore_partanno_segmentation_benchmark_v0_normal/02958343/1acfbda4ce0ec524bedced414fad522f.txt")
    for idx in range(0,1):
        depth = cv2.imread(PATH + '/depth/00' + str(idx) + '.exr', -1)
        rgb = cv2.imread(PATH + '/image/00' + str(idx) + '.png')
        size = rgb.shape[0]
        depth = np.array(depth[:,:,0])

        # cam_k and cam_W both obationed from blender
        camera_param = np.load(PATH + '/depth/cameras.npz')

        cam_K = camera_param["camera_mat_"+str(idx)]
        cam_W = camera_param["world_mat_"+str(idx)]

        loc3d, mask = depth_map_to_3d_torch(depth, cam_K, cam_W)
        loc3d_numpy = loc3d.cpu().detach().numpy() 
        mask_numpy = mask.cpu().detach().numpy() 

        for i in range(0, loc3d_numpy.shape[1]):
        	for j in range(0, loc3d_numpy.shape[2]):
        		pt = loc3d_numpy[:,i,j]
        		# print(int(mask_numpy[i,j]))
        		if int(mask_numpy[i,j]):
        			closest_index = closest_node(pt, annotations["pt"])
        			chamfer_distance(pt, annotations["pt"])
        			label = annotations["label"][closest_index]
        			rgb[j,i] = label
        			# print(label)
        cv2.imwrite("image" + str(idx) + ".png", rgb)
main()
