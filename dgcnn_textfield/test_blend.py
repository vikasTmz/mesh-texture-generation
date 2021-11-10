import os
import glob
import cv2
import imageio
import numpy as np
import random

import torch
import colour
import lpips
from skimage.metrics import structural_similarity as ssim
import random

l1 = torch.nn.L1Loss()
l2 = torch.nn.MSELoss()
loss_fn_alex = lpips.LPIPS(net='alex')

def metrics(gt, pred):
	ssim_loss = ssim(pred, gt, multichannel=True)
	gt = torch.from_numpy(gt).float().permute(2, 0, 1)
	pred = torch.from_numpy(pred).float().permute(2, 0, 1)
	l1_loss = l1(gt, pred)
	l2_loss = l2(gt, pred)		
	lpips_loss = loss_fn_alex(gt, pred)
	return {"L1":l1_loss.item(), "L2":l2_loss.item(), "LPIPS":lpips_loss.item(), "SSIM" : ssim_loss}


PRE_TRAINED = "/media/andy/Elements/TextureField_3D_FUTURE/%s/image"
LEARNED_MODELS = {
"vanilla":"/media/andy/Elements/texturefield_results/neurips/vanilla_3dfuture/results_testdata_full/generated/",
"ours":"/media/andy/Elements/texturefield_results/neurips/dgcnn_all_ImgEnc_3dfuture/test_new/generated",
"ptr_residual":"/media/andy/Elements/texturefield_results/neurips/vanilla_7dim_Residual_UniformSampling/test_full/generated",
"ptr_residual_pe":"/media/andy/Elements/texturefield_results/neurips/vanilla_7dim_Residual_UniformSampling_PE/test_full/generated"
# "ptr_original":"/media/andy/Elements/texturefield_results/neurips/vanilla_6dim_Original_nonuniSampling/test_full/generated",
}

TEST_PATH = "/media/andy/Elements/TextureField_3D_FUTURE/test.lst"
OUTPATH = "/media/andy/Elements/texturefield_results/neurips/cvpr_results/"

model = "61e7a2b9-98a2-3502-834c-38450d198544"

def read_map(path):
    data_map = imageio.imread(path)
    data_map = np.asarray(data_map)
    data_map = cv2.cvtColor(data_map, cv2.COLOR_BGR2RGB)
    return data_map

file = open(TEST_PATH, 'r')
Models = file.readlines()

def viz_full():
	for model in Models:
		model = model.split('\n')[0]
		combined = np.zeros((256*8,256*10,3))

		# get cond image
		random.seed(model)
		idx = random.randint(0, 9)
		path2cond = os.path.join('/media/andy/Elements/TextureField_3D_FUTURE/%s/input_image'%(model), str(idx).zfill(3) + '_texture.png')
		cond_img = read_map(path2cond)
		combined[-256:,256*5:256*6,:] = cond_img

		for i in range(10):
			path2confidence = os.path.join(PRE_TRAINED%(model), str(i).zfill(3) + '_eucld_heatmap.png')
			path2pretrained = os.path.join(PRE_TRAINED%(model), str(i).zfill(3) + '_pretrained.png')
			path2gt = os.path.join(PRE_TRAINED%(model), str(i).zfill(3) + '_texture.png')

			path2vanilla_model = os.path.join(LEARNED_MODELS["vanilla"], model + str(i).zfill(3) + '.png')
			confidence = read_map(path2confidence)
			pretrained = read_map(path2pretrained)
			vanilla_model = read_map(path2vanilla_model)
			vanilla_model = vanilla_model[-256:,:,:]
			gt = read_map(path2gt)
			mask = (gt != [0, 0, 0]).astype("float")

			# Euclidean Blend
			confidence = confidence / np.max(confidence)
			_confidence = np.sign(confidence-1) * (confidence - 1)

			combined[:256,256*i:256*(i+1),:] = gt

			combined[256:256*2,256*i:256*(i+1),:] =  vanilla_model
			# cv2.imwrite(OUTPATH+'%s/_learned_combined_%s_%d.png'%('euclidean_blend',model,i), combined)

			combined[256*2:256*3,256*i:256*(i+1),:] =  pretrained
			# cv2.imwrite(OUTPATH+'%s/_pretrained_combined_%s_%d.png'%('euclidean_blend',model,i), combined)

			# combined[256*3:256*4,256*i:256*(i+1),:] =  confidence * vanilla_model + _confidence * pretrained
			# cv2.imwrite(OUTPATH+'%s/combined_%s_%d.png'%('euclidean_blend',model,i), combined)

			# # L1 Blend
			# l1_learned = np.abs(gt - vanilla_model)
			# l1_learned = (l1_learned[:,:,0]+l1_learned[:,:,1]+l1_learned[:,:,2]) / 3
			# l1_learned = l1_learned[:,:,None]

			# l1_pretrained = np.abs(gt - pretrained)
			# l1_pretrained = (l1_pretrained[:,:,0]+l1_pretrained[:,:,1]+l1_pretrained[:,:,2]) / 3
			# l1_pretrained = l1_pretrained[:,:,None]

			# Delta-e blend
			gt = cv2.cvtColor(gt.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
			l1_learned = cv2.cvtColor(vanilla_model.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
			l1_pretrained = cv2.cvtColor(pretrained.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)

			l1_learned = colour.delta_E(l1_learned, gt)[:,:,None]
			l1_pretrained = colour.delta_E(l1_pretrained, gt)[:,:,None]

			mask_learned = (l1_learned < l1_pretrained).astype(float)
			mask_pretrained = (l1_learned >= l1_pretrained).astype(float)

			combined[256*3:256*4,256*i:256*(i+1),:1] = mask_learned * 255 * mask[:,:,:1]
			combined[256*3:256*4,256*i:256*(i+1),1:2] = mask_pretrained * 255 * mask[:,:,:1]
			combined[256*4:256*5,256*i:256*(i+1),:] = mask_pretrained * pretrained + mask_learned * vanilla_model

			combined[256*5:256*6,256*i:256*(i+1),:] = confidence * 255
			combined[256*6:256*7,256*i:256*(i+1),:] = confidence * vanilla_model + _confidence * pretrained

		cv2.imwrite(OUTPATH+'combined_%s.png'%(model), combined)

def viz_half():
	for model in Models:
		model = model.split('\n')[0]
		combined = np.zeros((256*5,256*5,3))

		# get cond image
		random.seed(model)
		idx = random.randint(0, 9)
		path2cond = os.path.join('/media/andy/Elements/TextureField_3D_FUTURE/%s/input_image'%(model), str(idx).zfill(3) + '_texture.png')
		cond_img = read_map(path2cond)
		combined[-256:,:256,:] = cond_img

		for i in range(5):
			path2confidence = os.path.join(PRE_TRAINED%(model), str(i).zfill(3) + '_eucld_heatmap.png')
			path2pretrained = os.path.join(PRE_TRAINED%(model), str(i).zfill(3) + '_pretrained.png')
			path2gt = os.path.join(PRE_TRAINED%(model), str(i).zfill(3) + '_texture.png')
			path2vanilla_model = os.path.join(LEARNED_MODELS["vanilla"], model + str(i).zfill(3) + '.png')
			path2our_model = os.path.join(LEARNED_MODELS["ours"], model + '_Q%d_'%(i) + 'C0.png')

			confidence = read_map(path2confidence)
			pretrained = read_map(path2pretrained)
			vanilla_model = read_map(path2vanilla_model)
			vanilla_model = vanilla_model[-256:,:,:]
			our_model = read_map(path2our_model)
			gt = read_map(path2gt)
			mask = (gt != [0, 0, 0]).astype("float")

			# Euclidean Blend
			confidence = confidence / np.max(confidence)
			_confidence = np.sign(confidence-1) * (confidence - 1)

			combined[:256,256*i:256*(i+1),:] = gt
			combined[256*1:256*2,256*i:256*(i+1),:] = confidence * 255
			combined[256*2:256*3,256*i:256*(i+1),:] =  confidence * vanilla_model + _confidence * pretrained
			combined[256*3:256*4,256*i:256*(i+1),:] = confidence * our_model + _confidence * pretrained

		cv2.imwrite(OUTPATH+'combined_%s.png'%(model), combined)

def viz_residual():
	def metrics(metric, fake, real):
		if metric == "l1":
			l1 = torch.nn.functional.l1_loss(torch.from_numpy(fake).float(), torch.from_numpy(real).float())
			return l1.item()

	count_1 = 0
	count_2 = 0
	count_3 = 0
	for model in Models:
		model = model.split('\n')[0]
		combined = np.zeros((256*5,256*10,3))

		# get cond image
		random.seed(model)
		idx = random.randint(0, 9)
		path2cond = os.path.join('/media/andy/Elements/TextureField_3D_FUTURE/%s/input_image'%(model), str(idx).zfill(3) + '_texture.png')
		cond_img = read_map(path2cond)
		combined[:256,256*5:256*6,:] = cond_img

		for i in range(10):
			path2confidence = os.path.join(PRE_TRAINED%(model), str(i).zfill(3) + '_eucld_heatmap.png')
			path2gt = os.path.join(PRE_TRAINED%(model), str(i).zfill(3) + '_texture.png')

			path2pretrained = os.path.join(PRE_TRAINED%(model), str(i).zfill(3) + '_pretrained.png')
			path2vanilla_model = os.path.join(LEARNED_MODELS["vanilla"], model + str(i).zfill(3) + '.png')
			path2residual = os.path.join(LEARNED_MODELS["ptr_residual"], model + str(i).zfill(3) + '.png')
			path2residual_pe = os.path.join(LEARNED_MODELS["ptr_residual_pe"], model + str(i).zfill(3) + '.png')

			confidence = read_map(path2confidence)
			gt = read_map(path2gt)

			pretrained = read_map(path2pretrained)
			vanilla_model = read_map(path2vanilla_model)
			vanilla_model = vanilla_model[-256:,:,:]
			residual_model = read_map(path2residual)
			residual_model = residual_model[-256:,:,:]
			residual_pe_model = read_map(path2residual_pe)
			residual_pe_model = residual_pe_model[-256:,:,:]

			mask = (gt != [0, 0, 0]).astype("float")

			# Euclidean Blend
			confidence = confidence / np.max(confidence)
			_confidence = np.sign(confidence-1) * (confidence - 1)

			combined[256*1:256*2,256*i:256*(i+1),:] = gt
			combined[256*2:256*3,256*i:256*(i+1),:] = vanilla_model
			combined[256*3:256*4,256*i:256*(i+1),:] = pretrained
			
			v1 = confidence * vanilla_model + _confidence * pretrained
			v2 = confidence * vanilla_model + _confidence * residual_model
			v3 = confidence * vanilla_model + _confidence * residual_pe_model

			l1_v1 = metrics('l1', v1, gt)
			l1_v2 = metrics('l1', v2, gt)
			l1_v3 = metrics('l1', v3, gt)
			
			values = np.array([l1_v1, l1_v2, l1_v3])
			index_min = np.argmin(values)

			if index_min == 0:
				combined[256*4:256*5,256*i:256*(i+1),:] =  v1
				count_1 += 1
			elif index_min == 1:
				combined[256*4:256*5,256*i:256*(i+1),:] =  v2
				count_2 += 1
			else:
				combined[256*4:256*5,256*i:256*(i+1),:] =  v3
				count_3 += 1

		cv2.imwrite(OUTPATH+'combined_%s.png'%(model), combined)

	print(count_1, count_2, count_3)

viz_residual()