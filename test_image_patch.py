import argparse
import torch
import os
import numpy as np
import datasets.crowd as crowd
from Networks import ALTGVT
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image
from torchvision import transforms
  # Ensure this matches your actual model import
#secondrun model_epoch-3.pth
# Configuration
MODEL_PATH = r"D:\UCF-QNRF_ECCV18\CCTrans_12-1-input-512_wot-0.1_wtv-0.01_reg-10.0_batch6\model_epoch-15.pth"# Path to trained model
INPUT_IMAGE = r"C:\Users\default.LAPTOP-3KOEUUQO\researchstep1\crowdcount-cascaded-mtl - Copy - Copy\makkah\IMG_15.jpg" # Path to input image
OUTPUT_DIR = "density map happy"  # Directory to save results
CROP_SIZE = 512  # Patch size used during training

# Ensure output directory exists
os.makedirs(OUTPUT_DIR, exist_ok=True)

class CrowdCounterInference:
    def __init__(self, model_path, device=None):
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self.load_model(model_path)
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

    def load_model(self, model_path):
        """Loads the trained model."""
          # Ensure this matches your actual model class
        model = ALTGVT.alt_gvt_large(pretrained=True)
        model.load_state_dict(torch.load(model_path, map_location=self.device))
        model.to(self.device)
        model.eval()
        return model

    def preprocess_image(self, img_path):
        """Loads and preprocesses an image."""
        img = Image.open(img_path).convert("RGB")
        img_tensor = self.transform(img).unsqueeze(0)  # Add batch dimension
        return img, img_tensor

    def predict(self, img_tensor):
        """Performs inference using patch-based processing (like val_epoch)."""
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
        cv2.imwrite(os.path.join(OUTPUT_DIR, "density_map.png"), density_map_rescaled)

        print(f"Estimated Count: {count:.2f}")
        return density_map, count

# Run inference
if __name__ == "__main__":
    predictor = CrowdCounterInference(MODEL_PATH)
    predictor.run_inference(INPUT_IMAGE)