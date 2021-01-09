import numpy as np
import math
import cv2
import os
import random
import string
from glob import glob

import torch
import point_cloud_utils as pcu
# from chamfer_distance import ChamferDistance

from depth_to_3d import depth_map_to_3d_torch 

def closest_node(node, nodes):
	nodes = np.asarray(nodes)
	deltas = nodes - node
	dist_2 = np.einsum('ij,ij->i', deltas, deltas)
	return np.argmin(dist_2)

def closest_node_updated(pt, pts, normal, normals):
	pts = np.asarray(pts)
	normals = np.asarray(normals)

	dist_1= np.linalg.norm(pts - pt, axis=1)
	dist_2 = np.linalg.norm((normals / np.linalg.norm(normals)) - (normal / np.linalg.norm(normal)), axis=1)
	# deltas1 = pts - pt
	# deltas2 = normals - normal
	# deltas2 = (normals / np.linalg.norm(normals)) - (normal / np.linalg.norm(normal))
	# dist_1 = np.einsum('ij,ij->i', deltas1, deltas1)
	# dist_2 = np.einsum('ij,ij->i', deltas2, deltas2)
	return np.argmin(dist_1)

# def chamfer_distance(node, nodes):
# 	chamfer_dist = ChamferDistance()
# 	dist1, dist2, idx1, idx2 = chamfer_dist(node, nodes)
# 	print(dist1, dist2, idx1, idx2)

def load_obj_file(filename):
	f = open(filename)
	input_mesh = {"pt":[], "normal":[], "label":[]}
	for line in f:
		linespt = line.split()
		if len(linespt) > 0:
			if linespt[0] == "vn":
				input_mesh["normal"].append([float(linespt[1]), float(linespt[2]), float(linespt[3])])
			elif linespt[0] == "v":
				input_mesh["pt"].append([float(linespt[1]), float(linespt[2]), float(linespt[3])])
				if len(linespt) > 4:
					input_mesh["label"].append([float(linespt[4])*255, float(linespt[5])*255, float(linespt[6])*255])

	f.close()
	input_mesh["pt"] = np.asarray(input_mesh["pt"])
	input_mesh["normal"] = np.asarray(input_mesh["normal"])

	return input_mesh

def load_partseg_file(filename):
	f = open(filename)
	annotations = {"pt":[], "label":[], "normal":[]}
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
		annotations["normal"].append([float(linespt[3]), float(linespt[4]), float(linespt[5])])
		annotations["label"].append(color)

	f.close()
	annotations["pt"] = np.asarray(annotations["pt"])
	annotations["normal"] = np.asarray(annotations["normal"])
	annotations["label"] = np.asarray(annotations["label"])

	return annotations

def main():
	PATH = "../../../ShapeNet/shapenet_textfield_car"
	samples = glob(PATH + "/*/")
	samples = ["../../../ShapeNet/shapenet_textfield_car/1acfbda4ce0ec524bedced414fad522f/"]
	for sample in samples:
		# print(sample)
		name = sample.split("/")[-2]
		annotations = load_partseg_file("../../../ShapeNet/shapenetcore_partanno_segmentation_benchmark_v0_normal/02958343/" + name + ".txt")
		# os.system('mkdir ' + sample + 'partlabel')
		# try:
		for idx in range(0,1):
			depth = cv2.imread(sample + 'depth/00' + str(idx) + '.exr', -1)
			rgb = cv2.imread(sample + 'image/00' + str(idx) + '.png')
			size = rgb.shape[0]
			depth = np.array(depth[:,:,0])

			# cam_k and cam_W both obationed from blender
			camera_param = np.load(sample + 'depth/cameras.npz')

			cam_K = camera_param["camera_mat_"+str(idx)]
			cam_W = camera_param["world_mat_"+str(idx)]

			loc3d_reshape, loc3d, mask = depth_map_to_3d_torch(depth, cam_K, cam_W)
			loc3d_numpy = loc3d.cpu().detach().numpy() 
			loc3d_reshape_numpy = loc3d_reshape.cpu().detach().numpy()
			mask_numpy = mask.cpu().detach().numpy() 
			loc3d_reshape_numpy = np.transpose(loc3d_reshape_numpy)

			loc3d_normal = pcu.estimate_normals(loc3d_reshape_numpy, k=10)

			for i in range(0, loc3d_numpy.shape[1]):
				for j in range(0, loc3d_numpy.shape[2]):
					pt = loc3d_numpy[:,i,j]
					normal = loc3d_normal[(i+1)*(j+1)-1,:]
					if int(mask_numpy[i,j]):
						closest_index = closest_node_updated(pt, annotations["pt"], normal, annotations["normal"])
						label = annotations["label"][closest_index]
						rgb[j,i] = label

			# loc3d_numpy = load_obj_file('../results/depth_3d_w-normals.obj')
			# annotations = load_obj_file("../../../ShapeNet/shapenetcore_partanno_segmentation_benchmark_v0_normal/02958343/" + name + ".obj")

			# for i in range(0, loc3d_numpy["pt"].shape[0]):
			# 	pt = loc3d_numpy["pt"][i]
			# 	normal = loc3d_numpy["normal"][i]
			# 	closest_index = closest_node_updated(pt, annotations["pt"], normal, annotations["normal"])
			# 	# closest_index = closest_node(pt, annotations["pt"])
			# 	label = annotations["label"][closest_index]
			# 	rgb[i%256,i//256] = label
			# 	break


			cv2.imwrite(sample + "partlabel/00" + str(idx) + ".png", rgb)
		# except:
		# 	print("Failed : ", name)

main()
