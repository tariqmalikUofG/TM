import os
import time
import cv2
import h5py
import numpy as np
import scipy.io
from scipy.ndimage.filters import gaussian_filter
import glob

# Set dataset root
root = r'D:\UCF-QNRF_ECCV18\UCF-QNRF_ECCV18'
img_train_path = os.path.join(root, 'Train')
img_test_path = os.path.join(root, 'Test')

# Save paths
save_train_img_path = os.path.join(root, 'train_data', 'images')
save_test_img_path = os.path.join(root, 'test_data', 'images')

# Create directories if they don't exist
os.makedirs(save_train_img_path, exist_ok=True)
os.makedirs(save_test_img_path, exist_ok=True)

# Load images
img_paths = []
for path in [img_train_path, img_test_path]:
    img_paths.extend(glob.glob(os.path.join(path, '*.jpg')))

img_paths.sort()

# Expected dimensions
expected_height, expected_width = 768, 1152

for img_path in img_paths:
    Img_data = cv2.imread(img_path)

    # Check if image is loaded
    if Img_data is None:
        print(f"❌ Failed to load image: {img_path}")
        continue

    # Print original image size
    print(f"📷 Original size of {os.path.basename(img_path)}: {Img_data.shape[:2]} (Height x Width)")

    # Load ground truth points
    gt_path = img_path.replace('.jpg', '_ann.mat')
    if not os.path.exists(gt_path):
        print(f"⚠️ Ground truth file not found for {img_path}")
        continue

    Gt_data = scipy.io.loadmat(gt_path)['annPoints']

    # Resize image and ground truth points
    if Img_data.shape[1] >= Img_data.shape[0]:
        rate_1 = expected_width / Img_data.shape[1]
        rate_2 = expected_height / Img_data.shape[0]
    else:
        rate_1 = expected_width / Img_data.shape[0]
        rate_2 = expected_height / Img_data.shape[1]

    Img_data = cv2.resize(Img_data, (0, 0), fx=rate_2, fy=rate_1)
    Gt_data[:, 0] *= rate_2
    Gt_data[:, 1] *= rate_1

    # Print resized image size
    print(f"✅ Resized to: {Img_data.shape[:2]} (Height x Width)")

    # Validate final size
    if Img_data.shape[0] != expected_height or Img_data.shape[1] != expected_width:
        print(f"⚠️ Dimension mismatch in {os.path.basename(img_path)}: {Img_data.shape[:2]}")
    else:
        print(f"✔️ Correct dimensions for {os.path.basename(img_path)}")

    # Create keypoint map
    kpoint = np.zeros((Img_data.shape[0], Img_data.shape[1]))
    for x, y in Gt_data:
        if int(y) < Img_data.shape[0] and int(x) < Img_data.shape[1]:
            kpoint[int(y), int(x)] = 1

    # Determine save path
    fname = os.path.basename(img_path)
    if 'Train' in img_path:
        save_dir = save_train_img_path
    else:
        save_dir = save_test_img_path

    save_path = os.path.join(save_dir, fname)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    cv2.imwrite(save_path, Img_data)

    # Save H5 file with ground truth count
    h5_path = save_path.replace('.jpg', '.h5').replace('images', 'gt_density_map')
    os.makedirs(os.path.dirname(h5_path), exist_ok=True)
    with h5py.File(h5_path, 'w') as hf:
        hf['gt_count'] = np.sum(kpoint)

    # Create and save density map
    density_map = gaussian_filter(kpoint, 2)
    density_map = (density_map / np.max(density_map) * 255).astype(np.uint8)
    density_map = cv2.applyColorMap(density_map, 2)
    result = np.hstack((density_map, Img_data))
    cv2.imwrite(h5_path.replace('gt_density_map', 'gt_show').replace('.h5', '.jpg'), result)

    print(f"💾 Processed and saved: {save_path}\n{'-'*60}")
