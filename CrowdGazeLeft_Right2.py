import os
import cv2
import torch
import numpy as np
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
from Networks import ALTGVT  # Ensure this is correctly imported

# Configuration
MODEL_PATH = r"D:\UCF-QNRF_ECCV18\CCTrans_12-1-input-512_wot-0.1_wtv-0.01_reg-10.0_batch4\model_epoch-0.pth"
DATA_PATH = r"C:\Users\default.LAPTOP-3KOEUUQO\researchstep1\crowdcount-cascaded-mtl - Copy - Copy\makkah"
OUTPUT_DIR = "density_map_output"
CROP_SIZE = 512  # Patch size used during training
VERTICAL_LINE_MARGIN = 1  # Optical flow tracking margin
DENSITY_THRESHOLD = 0.005  # Threshold value for high density areas

# Ensure output directory exists
os.makedirs(OUTPUT_DIR, exist_ok=True)


def resize_image_aspect_ratio(image, min_size=512):
    """Resizes an image to ensure the shortest side is at least min_size while maintaining aspect ratio."""
    h, w = image.shape[:2]
    if h < min_size or w < min_size:
        scale = min_size / min(h, w)  # Scale factor to make the shortest side 512
        new_w, new_h = int(w * scale), int(h * scale)
        resized_image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
        print(f"Resized from {h}x{w} to {new_h}x{new_w}")
        return resized_image
    return image  # Return original if no resizing needed


class CrowdCounterInference:
    def __init__(self, model_path, device=None):
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self.load_model(model_path)
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def load_model(self, model_path):
        """Loads the trained ALTGVT model."""
        model = ALTGVT.alt_gvt_large(pretrained=True)
        model.load_state_dict(torch.load(model_path, map_location=self.device))
        model.to(self.device)
        model.eval()
        return model

    def preprocess_image(self, img_path):
        """Loads and preprocesses an image for inference."""
        img = Image.open(img_path).convert("RGB")
        img = resize_image_aspect_ratio(np.array(img))  # Resize if needed
        img = Image.fromarray(img)  # Convert back to PIL
        img_tensor = self.transform(img).unsqueeze(0)  # Add batch dimension
        return img, img_tensor

    def predict(self, img_tensor):
        """Performs inference using patch-based processing."""
        img_tensor = img_tensor.to(self.device)
        b, c, h, w = img_tensor.size()
        rh, rw = CROP_SIZE, CROP_SIZE  # Crop size used during training

        # Process image in overlapping patches
        crop_imgs, crop_masks = [], []
        for i in range(0, h, rh):
            for j in range(0, w, rw):
                gis, gie = max(min(h - rh, i), 0), min(h, i + rh)
                gjs, gje = max(min(w - rw, j), 0), min(w, j + rw)

                crop_imgs.append(img_tensor[:, :, gis:gie, gjs:gje])
                mask = torch.zeros([b, 1, h, w]).to(self.device)
                mask[:, :, gis:gie, gjs:gje].fill_(1.0)
                crop_masks.append(mask)

        crop_imgs, crop_masks = torch.cat(crop_imgs, dim=0), torch.cat(crop_masks, dim=0)

        # Forward pass in small batches
        crop_preds = []
        nz, bz = crop_imgs.size(0), 4  # Reduce batch size if OOM occurs
        for i in range(0, nz, bz):
            gs, gt = i, min(nz, i + bz)
            with torch.no_grad():
                crop_pred, _ = self.model(crop_imgs[gs:gt])

            _, _, h1, w1 = crop_pred.size()
            crop_pred = (
                F.interpolate(
                    crop_pred, size=(h1 * 8, w1 * 8), mode="bilinear", align_corners=True
                ) / 64
            )
            crop_preds.append(crop_pred)

        crop_preds = torch.cat(crop_preds, dim=0)

        # Merge overlapping predictions
        idx = 0
        pred_map = torch.zeros([b, 1, h, w]).to(self.device)
        for i in range(0, h, rh):
            for j in range(0, w, rw):
                gis, gie = max(min(h - rh, i), 0), min(h, i + rh)
                gjs, gje = max(min(w - rw, j), 0), min(w, j + rw)
                pred_map[:, :, gis:gie, gjs:gje] += crop_preds[idx]
                idx += 1

        # Normalize overlapping regions
        mask = crop_masks.sum(dim=0).unsqueeze(0)
        output_density = pred_map / mask

        # Compute crowd count
        estimated_count = torch.sum(output_density).item()
        return output_density.squeeze().cpu().numpy(), estimated_count

    def run_inference(self, img_path):
        """Loads an image, runs inference, and saves results."""
        img, img_tensor = self.preprocess_image(img_path)
        density_map, count = self.predict(img_tensor)

        # Save density map
        density_map_rescaled = (density_map / density_map.max() * 255).astype(np.uint8)
        cv2.imwrite(os.path.join(OUTPUT_DIR, f"density_map_{os.path.basename(img_path)}.png"), density_map_rescaled)

        # Create visualization with high density areas highlighted in red
        original_img = np.array(Image.open(img_path).convert("RGB"))
        original_img = resize_image_aspect_ratio(original_img)  # Resize if needed
        
        # Create a visualization mask for high density areas
        # Resize density map to match original image dimensions
        density_map_resized = cv2.resize(density_map, (original_img.shape[1], original_img.shape[0]))
        
        # Create a red overlay for areas with density above threshold
        red_overlay = np.zeros_like(original_img)
        red_overlay[:, :, 0] = 255  # Red channel
        
        # Create binary mask where density exceeds threshold
        high_density_mask = (density_map_resized > DENSITY_THRESHOLD).astype(np.uint8)
        
        # Apply the mask to the red overlay with alpha blending
        alpha = 0.5  # Transparency level
        for c in range(3):  # Apply to each color channel
            original_img[:, :, c] = original_img[:, :, c] * (1 - alpha * high_density_mask) + \
                                   red_overlay[:, :, c] * (alpha * high_density_mask)
        
        # Save the visualization image
        cv2.imwrite(os.path.join(OUTPUT_DIR, f"density_viz_{os.path.basename(img_path)}"), original_img)

        print(f"Frame {os.path.basename(img_path)}: Total People: {count:.2f}")
        return density_map, count


def track_movement():
    """Tracks people moving left and right using optical flow."""
    predictor = CrowdCounterInference(MODEL_PATH)

    prev_frame = None
    prev_density_map = None
    total_left_moving = 0
    total_right_moving = 0

    # Get sorted list of image filenames
    image_filenames = sorted(
        [f for f in os.listdir(DATA_PATH) if f.startswith("IMG_") and f.endswith(".jpg")],
        key=lambda x: int(x.split("_")[1].split(".")[0])
    )

    for image_filename in image_filenames[::5]:  # Process every 2nd image
        image_path = os.path.join(DATA_PATH, image_filename)
        current_frame = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

        if current_frame is None:
            print(f"Skipping missing file: {image_filename}")
            continue

        # Resize for optical flow if needed
        current_frame = resize_image_aspect_ratio(current_frame)

        # Ensure prev_frame is also resized if needed
        if prev_frame is not None:
            prev_frame = resize_image_aspect_ratio(prev_frame)

        # Compute density map for the current frame
        current_density_map, estimated_count = predictor.run_inference(image_path)

        if prev_frame is not None and prev_density_map is not None:
            # Compute optical flow
            current_flow = cv2.calcOpticalFlowFarneback(prev_frame, current_frame, None,
                                                        pyr_scale=0.5, levels=3, winsize=15,
                                                        iterations=3, poly_n=5, poly_sigma=1.2,
                                                        flags=0)

            center_x = current_flow.shape[1] // 2  # Middle of the frame
            horizontal_flow = current_flow[:, center_x - VERTICAL_LINE_MARGIN:center_x, 0]

            # Compute movement
            weighted_flow = horizontal_flow * prev_density_map[:, center_x - VERTICAL_LINE_MARGIN:center_x]

            total_left_moving += abs(np.sum(weighted_flow[weighted_flow < 0]))
            total_right_moving += np.sum(weighted_flow[weighted_flow > 0])

            print(f"Moving left: {total_left_moving:.2f}, Moving right: {total_right_moving:.2f}")

        prev_frame = current_frame
        prev_density_map = current_density_map


if __name__ == "__main__":
    track_movement()