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

    # Resize image while keeping aspect ratio
    h_ratio = expected_height / Img_data.shape[0]
    w_ratio = expected_width / Img_data.shape[1]
    scale_ratio = min(h_ratio, w_ratio)

    new_width = int(Img_data.shape[1] * scale_ratio)
    new_height = int(Img_data.shape[0] * scale_ratio)

    # Resize image
    Img_data = cv2.resize(Img_data, (new_width, new_height))
    Gt_data *= scale_ratio

    # Pad image to match expected size
    pad_h = expected_height - new_height
    pad_w = expected_width - new_width

    Img_data = cv2.copyMakeBorder(Img_data, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0)

    # Adjust ground truth points for padding
    Gt_data[:, 0] = np.clip(Gt_data[:, 0], 0, expected_width - 1)
    Gt_data[:, 1] = np.clip(Gt_data[:, 1], 0, expected_height - 1)

    # Validate final size
    if Img_data.shape[0] != expected_height or Img_data.shape[1] != expected_width:
        print(f"⚠️ Dimension mismatch in {os.path.basename(img_path)}: {Img_data.shape[:2]}")
    else:
        print(f"✔️ Correct dimensions for {os.path.basename(img_path)}")

    # Create keypoint map
    kpoint = np.zeros((expected_height, expected_width))
    for x, y in Gt_data:
        x, y = int(x), int(y)
        if y < expected_height and x < expected_width:
            kpoint[y, x] = 1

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

print("✅ Preprocessing Complete.")
