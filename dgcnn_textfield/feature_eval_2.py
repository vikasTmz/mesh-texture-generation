import os
import numpy as np
import cv2
import glob
from torchvision.utils import save_image
import torch

def export_nocs_wcolor(nocs_pc, filename):
	with open(filename, 'w') as f:
		for nocs in nocs_pc:
			f.write("# PointSet3D serialized file\n")
			indices = np.random.randint(nocs.nPoints, size=2048)
			nocs.Points = nocs.Points[indices,:]
			nocs.Colors = nocs.Colors[indices,:]
			nocs.nPoints = 2048
			for i in range(nocs.nPoints):
				f.write('v {:.4f} {:.4f} {:.4f} {:.4f} {:.4f} {:.4f}\n'.format(nocs.Points[i, 0], \
						nocs.Points[i, 1], nocs.Points[i, 2], nocs.Colors[i, 2], nocs.Colors[i, 1], nocs.Colors[i, 0]))


def visualize(idx, feats, pts, mask, index, row, col, source,
			thres, gthres, cthres, real_img=None, space="feats"):
	# query_feat = feats[:,:,row,col]
	# query_pt = pts[:,:,row,col]
	# import pdb
	# pdb.set_trace()
	query_feat = feats.squeeze()[index, :]
	query_pt = pts.squeeze()[index, :]


	size = feats.size()

	if space == "feats":
		query = query_feat
		search_space = feats.squeeze()
	else:
		query = query_pt
		search_space = pts.squeeze()

	#distances = np.zeros((128,128,3))
	#distances = torch.zeros((search_space.shape[0], 3))
	distancesSRC = torch.zeros((search_space.shape[0], 2))
	distancesSRC[:, 0] = 255  # blue
	#distances[:, 1] = 255  # blue

	visSRC = torch.zeros((mask.shape[0] ** 2, 3))
	#visSRC[:, 1] = 255  # blue

	#distances[:,:,0] = 255 # blue
	# distances[:,:,:3] = real_img

	# for i in range(size[2]):
	# 	for j in range(size[3]):
	# 		dist = torch.cdist(query, search_space[:,:,i,j], p=2)
	# 		if dist.item() < thres:
	# 			distances[i,j,2] = 255 - (pow(dist.item(),1)  * 400)

	dist = torch.cdist(query, search_space, p=2)[0]
	gdist = torch.cdist(query[:,0:128], search_space[:,0:128], p=2)[0]
	cdist = torch.cdist(query[:,128:256], search_space[:,128:256], p=2)[0]

	# set threshold to one std beneath mean feature-distance
	thres = torch.mean(dist)-torch.std(dist)
	gthres = torch.mean(gdist) - torch.std(gdist)
	cthres = torch.mean(cdist) - torch.std(cdist)

	update = (dist<thres)
	gupdate = (gdist<gthres)
	cupdate = (cdist < cthres)
	dist = 255 - (pow(dist, 1) * 400)
	gdist = 255 - (pow(gdist, 1) * 400)
	cdist = 255 - (pow(cdist, 1) * 400)
	dist = dist.where(update, torch.as_tensor(0.0)).unsqueeze(1)
	gdist = gdist.where(gupdate, torch.as_tensor(0.0)).unsqueeze(1)
	cdist = cdist.where(cupdate, torch.as_tensor(0.0)).unsqueeze(1)
	distances = torch.cat((distancesSRC, dist),1)
	gdistances = torch.cat((distancesSRC, gdist), 1)
	cdistances = torch.cat((distancesSRC, cdist), 1)


	#dist[torch.where(dist >= thres)] = 0
	#distances[:, 2] = dist
	#distances[torch.where(dist < thres), 2] = 255 - (pow(dist, 1) * 400)

	#distances[torch.where(dist >= thres), 2] = 255 - (pow(dist, 1) * 400)
	distances[index, :] = torch.as_tensor([255., 255., 255.])
	gdistances[index, :] = torch.as_tensor([255., 255., 255.])
	cdistances[index, :] = torch.as_tensor([255., 255., 255.])


	# distances[row,col,2] = 255 # red
	# distances[row,col,1] = 255 # green
	# distances[row,col,0] = 255

	map = torch.reshape(mask, (1, -1)).squeeze().nonzero().repeat(1, 3)

	vis = visSRC.scatter_(0, map.cpu(), distances.cpu())
	vis = vis.transpose(0, 1)
	vis = vis.reshape(mask.shape[0], mask.shape[1], -1)
	vis = vis.reshape(3, mask.shape[0], mask.shape[1])

	gvis = visSRC.scatter_(0, map.cpu(), gdistances.cpu())
	gvis = gvis.transpose(0, 1)
	gvis = gvis.reshape(mask.shape[0], mask.shape[1], -1)
	gvis = gvis.reshape(3, mask.shape[0], mask.shape[1])

	cvis = visSRC.scatter_(0, map.cpu(), cdistances.cpu())
	cvis = cvis.transpose(0, 1)
	cvis = cvis.reshape(mask.shape[0], mask.shape[1], -1)
	cvis = cvis.reshape(3, mask.shape[0], mask.shape[1])


	#switch background/highlights color:
	# sr = vis[0, :, :]
	# vis[0, :, :] = vis[2, :, :]
	# vis[2, :, :] = sr
	# import pdb
	# pdb.set_trace()
	save_image(vis, "FS.%d_%.3f-%d_%d_%s.png"%(idx,thres,row,col,space))

	#switch background/highlights color:
	# sr = gvis[0, :, :]
	# gvis[0, :, :] = gvis[2, :, :]
	# gvis[2, :, :] = sr
	save_image(gvis, "FS.%d.GEO_%.3f-%d_%d_%s.png" % (idx, gthres, row, col, space))

	#switch background/highlights color:
	# sr = cvis[0, :, :]
	# cvis[0, :, :] = cvis[2, :, :]
	# cvis[2, :, :] = sr
	save_image(cvis, "FS.%d.COND_%.3f-%d_%d_%s.png" % (idx, cthres, row, col, space))
	#cv2.imwrite("_%d-%d_%d_%s.png"%(thres,row,col,space), vis)

def main(row, col, thres, gthres, cthres, idx=0):
	# if source == "FILM":
	# 	PATH = "./overfit/05_09_2021/ORG_FiLM_3chairs/test"
	# 	# real_img = cv2.imread('%s/real/43703ab1-caf3-4f95-a710-2743e4cad4e100%d.png'%(PATH, idx))
	# elif source == "ORG":
	# 	PATH = "./overfit/05_09_2021/ORG_3chairs/test"
	# elif source == "ORG_PE":
	# 	PATH = "./overfit/05_09_2021/ORG_PE_3chairs/test"
	# elif source == "FILM_PE":
	# 	PATH = "./overfit/05_09_2021/FILM_PE_3chairs/test"
	#
	# feats = torch.load('%s/SINGLE_PASS_features_%d.pt' %(PATH, idx), map_location=torch.device('cpu'))
	# pts = torch.load('%s/SINGLE_PASS_points_%d.pt' %(PATH, idx), map_location=torch.device('cpu'))

	PATH = "/home/avd/Downloads/.blender/neurips/mesh-texture-generation/dgcnn_textfield/out/3dfuture_chair/split_dgcnn_all_PE_FiLM_3dfuture/vis._scrap/feature-space/"
	feats = torch.load('%s/features_local_%d.pt' %(PATH, idx), map_location=torch.device('cpu'))
	pts = torch.load('%s/points_%d.pt' %(PATH, idx), map_location=torch.device('cpu'))
	mask = torch.load('%s/mask_%d.pt' % (PATH, idx), map_location=torch.device('cpu'))
	# temp:
	geofeat = torch.load('%s/features_global_%d.pt' %(PATH, idx), map_location=torch.device('cpu'))


	if len(mask.shape) == 3:
		print('!!!: mask has 3 dim, possibly generated with #batches>1? Using first mask')
		mask = mask[0, :, :]

	feats = torch.transpose(feats[0, :, :], 0, 1)
	pts = torch.transpose(pts[0, :, :], 0, 1)


	# feats = feats.view(1,128,128,128)
	# pts = pts.view(1,3,128,128)

	# query point in image space
	# row = row
	# col = col
	index = torch.where(torch.all(torch.as_tensor([row, col]) == mask.nonzero(), dim=1))[0]
	if len(index) == 0:
		print('Entered query point not on object')
		raise

	visualize(idx, feats, pts, mask, index, row, col, source,
		thres=thres, gthres=gthres, cthres=cthres, real_img=None, space="feats")

row=128
col=128
thres=0.9
gthres=0.85
cthres=1.2
source=''
idx=2
main(row, col, thres, gthres, cthres, idx)
