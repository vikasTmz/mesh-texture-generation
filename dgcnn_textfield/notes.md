New data generation:
- for every image in /images and /visualize/image, generate new data for them with respect to random conditioning image (selected based on seed)

- Don't forget to normalize heatmap [TODO]
- Don't forget to save NEW pointcloud.npz [DONE]
- Setting NN size [TODO]

Ways to generate new data:
- get all query points from /images and /visualize/image and feed it to dgcnn
- or sample 2048x12 points and then do NN search between the query points and these random input points that were fed to the dgcnn

Input to vanilla residual
- All or just points
