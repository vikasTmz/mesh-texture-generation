'''
Reproject and transform object giving depth image
'''
import numpy as np
import pdb
import scipy.linalg as linalg
import math
import cv2
import os
import random
import string
import json

# shapenet_id = "6d89098a33908cbd77b59844decf6d46"
shapenet_id ="6ee903e016ebbd66921cb81cb1632a5e"
# shapenet_id = "5fc83a88645b1869514e3d96995c555d"
PATH = "/mnt/c/Users/vikas/Documents/Brown_MSCS/Research/ShapeTextureRepresntations/ShapeNet/shapenet_XNOCS/train/02958343/" + shapenet_id
#6ee903e016ebbd66921cb81cb1632a5e"


# filename = ''.join(random.choice(string.ascii_uppercase + string.digits) for _ in range(7))
f = open(shapenet_id + '-nocs_3d.obj','w')

for views in range(0,5):
	for depth in range(0,2):
	    nocs = cv2.imread(PATH + '/frame_0000000' + str(views) + '_NOXRayTL_0' + str(depth) + '.png')
	    rgb = cv2.imread(PATH + '/frame_0000000' + str(views) + '_Color_0' + str(depth) + '.png')
	    
	    cam_f = open(PATH + '/frame_0000000' + str(views) + '_CameraPose.json') 
	    cam = json.load(cam_f)
	    # x,y,z = cam["position"]["x"], cam["position"]["y"], cam["position"]["z"]
	    # f.write('v ' + str(x) + ' ' + str(y) + ' ' + str(z) + \
	         			# ' ' + str(1) + ' ' + str(1) + ' ' + str(1) + '\n')
	    h,w,_ = nocs.shape
	    for row in range(h):
	    	for col in range(w):
	    		if not np.array_equal(nocs[row,col], np.array([255,255,255])):
	    			x,y,z = (nocs[row,col] / 255) #+ np.array([0.5,0.5,0.5]) 
	    			r,g,b = rgb[row,col] / 255
	    			f.write('v ' + str(x) + ' ' + str(y) + ' ' + str(z) + \
	         			' ' + str(b) + ' ' + str(g) + ' ' + str(r) + '\n')

f.write('v 0 0 0 1 1 1 \n')
f.write('v 1 1 1 1 1 1 \n')
f.write('v 0 0 1 1 1 1 \n')
f.write('v 0 1 1 1 1 1 \n')
f.write('v 1 0 1 1 1 1 \n')
f.write('v 1 1 0 1 1 1 \n')

f.close()
