import os
import glob
import logging
import cv2
import numpy as np
# pyrefly: ignore [missing-import]
import torch
# pyrefly: ignore [missing-import]
import segmentation_models_pytorch as smp

# Import your existing Kaggle hair removal logic
from hair_removal import hair_grayscale_and_remove

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def load_acne_model(model_path: str, device: torch.device) -> torch.nn.Module:
    """Initializes the U-Net model and loads the pre-trained weights."""
    logger.info(f"Loading acne detection model from {model_path}...")
    model = smp.Unet(
        encoder_name="efficientnet-b2",
        encoder_weights=None,
        in_channels=3,
        classes=1,
    )
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at {model_path}")
        
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model

def load_realesrgan_model(device: torch.device) -> object:
    from rrdbnet import RRDBNet
    from realesrgan_runner import RealESRGANer
    
    logger.info("Loading Real-ESRGAN x4 upscaler...")
    model = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
    model_path = os.path.join('models', 'RealESRGAN_x4plus.pth')
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Upscaler model not found at {model_path}. Please download it.")
        
    upsampler = RealESRGANer(
        scale=4,
        model_path=model_path,
        dni_weight=None,
        model=model,
        tile=0,
        tile_pad=10,
        pre_pad=0,
        half=device.type=='cuda',
        gpu_id=0 if device.type=='cuda' else None
    )
    return upsampler

def generate_safe_skin_mask(image_bgr: np.ndarray) -> np.ndarray:
    """Uses YCrCb color space to roughly detect skin and block out background."""
    img_ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
    lower = np.array([0, 133, 77], dtype=np.uint8)
    upper = np.array([255, 173, 127], dtype=np.uint8)
    skin_mask = cv2.inRange(img_ycrcb, lower, upper)
    
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_CLOSE, kernel)
    skin_mask = cv2.morphologyEx(skin_mask, cv2.MORPH_OPEN, kernel)
    return skin_mask

def detect_acne(image_bgr: np.ndarray, model: torch.nn.Module, device: torch.device) -> np.ndarray:
    """Runs the AI model on the full face image to generate a binary acne mask."""
    original_h, original_w = image_bgr.shape[:2]
    
    # 1. Pad image to a square BEFORE resizing to prevent aspect-ratio warping
    max_dim = max(original_h, original_w)
    square_img = np.zeros((max_dim, max_dim, 3), dtype=np.uint8)
    
    y_offset = (max_dim - original_h) // 2
    x_offset = (max_dim - original_w) // 2
    square_img[y_offset:y_offset+original_h, x_offset:x_offset+original_w] = image_bgr
    
    # 2. Preprocess the perfectly square image for the AI
    img_rgb = cv2.cvtColor(square_img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (1024, 1024), interpolation=cv2.INTER_LINEAR)
    img_norm = img_resized.astype(np.float32) / 255.0
    
    # Transpose to (Channels, Height, Width) and add batch dimension
    img_tensor = torch.tensor(np.transpose(img_norm, (2, 0, 1))).unsqueeze(0).to(device)

    with torch.no_grad():
        preds = model(img_tensor)
        preds_sig = torch.sigmoid(preds)

    # 3. Post-processing: scale back up to the square max_dim resolution
    mask_pred_1024 = (preds_sig[0, 0].cpu().numpy() * 255).astype(np.uint8)
    global_square_mask = cv2.resize(
        mask_pred_1024, (max_dim, max_dim), interpolation=cv2.INTER_NEAREST
    )
    
    # 4. Crop the mask back to the original image dimensions
    global_acne_mask = global_square_mask[y_offset:y_offset+original_h, x_offset:x_offset+original_w]
    
    # 5. Threshold (lowered to 120 to capture the FULL pimple, not just the tip)
    _, binary_mask = cv2.threshold(global_acne_mask, 120, 255, cv2.THRESH_BINARY)
    
    # 6. Dilate slightly to ensure the bounding box completely swallows the pimple
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    binary_mask = cv2.dilate(binary_mask, kernel, iterations=1)
    
    return binary_mask

def extract_acne_patches(image_bgr: np.ndarray, acne_mask: np.ndarray, padding: int = 50) -> list:
    """Finds individual acne lesions and crops padded squares around them."""
    contours, _ = cv2.findContours(acne_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    img_h, img_w = image_bgr.shape[:2]
    
    patches = []
    for idx, contour in enumerate(contours):
        # Filter out very tiny remnants that aren't real acne
        area = cv2.contourArea(contour)
        if area < 15:
            continue
            
        x, y, w, h = cv2.boundingRect(contour)
        
        # Calculate padded bounding box, keeping it strictly within image boundaries
        x1 = max(0, x - padding)
        y1 = max(0, y - padding)
        x2 = min(img_w, x + w + padding)
        y2 = min(img_h, y + h + padding)
        
        # Ensure the crop has positive dimensions
        if x2 <= x1 or y2 <= y1:
            continue
            
        patch = image_bgr[y1:y2, x1:x2].copy()
        patches.append({
            "id": idx,
            "patch": patch,
            "bbox": (x1, y1, x2, y2)
        })
        
    return patches

def remove_hair_from_patch(patch_bgr: np.ndarray, kernel_size: int = 11) -> tuple:
    """Applies the hair removal algorithm strictly to the isolated patch."""
    # hair_grayscale_and_remove returns: gray, hair_mask, result, density
    _, hair_mask, cleaned_patch, density = hair_grayscale_and_remove(patch_bgr, kernel_size)
    return cleaned_patch, hair_mask, density

def reconstruct_full_image(original_bgr: np.ndarray, cleaned_patches_data: list) -> np.ndarray:
    """Seamlessly pastes the hair-free patches back into their original locations."""
    reconstructed = original_bgr.copy()
    for data in cleaned_patches_data:
        x1, y1, x2, y2 = data["bbox"]
        cleaned_patch = data["cleaned_patch"]
        reconstructed[y1:y2, x1:x2] = cleaned_patch
        
    return reconstructed

def process_single_image(image_path: str, save_dir: str, model: torch.nn.Module, device: torch.device, upsampler=None, macro_mode=False):
    """Executes the full pipeline for a single image and saves outputs."""
    filename = os.path.basename(image_path)
    base_name, _ = os.path.splitext(filename)
    logger.info(f"Processing: {filename}")
    
    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        logger.error(f"Failed to read {image_path}")
        return

    if macro_mode:
        logger.info("MACRO MODE ENABLED: Bypassing AI acne detection and running full-image hair removal...")
        # Extreme close-ups have extremely thick hairs, so we need a massive 35x35 morphological kernel
        cleaned_image, full_hair_mask, density = remove_hair_from_patch(image_bgr, kernel_size=35)
        
        if upsampler is not None:
            logger.info("Upscaling macro-cleaned image using Real-ESRGAN...")
            cleaned_image, _ = upsampler.enhance(cleaned_image, outscale=4)
            
        cv2.imwrite(os.path.join(save_dir, f"{base_name}_final_reconstructed.png"), cleaned_image)
        logger.info(f"-> Saved final macro-cleaned image for {filename}.")
        return

    # 1. Detect Acne (The AI Engine)
    acne_mask = detect_acne(image_bgr, model, device)
    cv2.imwrite(os.path.join(save_dir, f"{base_name}_acne_mask.png"), acne_mask)

    # 2. Extract squared patches with padding
    patches_data = extract_acne_patches(image_bgr, acne_mask, padding=50)
    logger.info(f"-> Detected {len(patches_data)} isolated acne spots.")

    cleaned_patches_data = []
    for data in patches_data:
        patch = data["patch"]
        patch_id = data["id"]
        
        # 3. Localized Hair Removal (Only on the square)
        cleaned_patch, patch_hair_mask, density = remove_hair_from_patch(patch)
        
        data["cleaned_patch"] = cleaned_patch
        data["density"] = density
        cleaned_patches_data.append(data)
        
        # Save individual patches so you can inspect them visually!
        patch_dir = os.path.join(save_dir, "patches", base_name)
        os.makedirs(patch_dir, exist_ok=True)
        cv2.imwrite(os.path.join(patch_dir, f"spot_{patch_id:03d}_original.png"), patch)
        cv2.imwrite(os.path.join(patch_dir, f"spot_{patch_id:03d}_cleaned.png"), cleaned_patch)

    # 4. Reconstruct the final image
    final_image = reconstruct_full_image(image_bgr, cleaned_patches_data)
    
    if upsampler is not None:
        logger.info("Upscaling final reconstructed image using Real-ESRGAN...")
        final_image, _ = upsampler.enhance(final_image, outscale=4)
        
    cv2.imwrite(os.path.join(save_dir, f"{base_name}_final_reconstructed.png"), final_image)
    logger.info(f"-> Saved final reconstructed image for {filename}.")

def run_pipeline(input_dir: str, output_dir: str, model_path: str, macro_mode=False):
    """Main orchestrator function."""
    os.makedirs(output_dir, exist_ok=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_acne_model(model_path, device)
    
    # Load Real-ESRGAN Upscaler
    upsampler = load_realesrgan_model(device)
    
    image_paths = []
    for ext in ("*.jpg", "*.jpeg", "*.png", "*.webp", "*.bmp"):
        image_paths.extend(glob.glob(os.path.join(input_dir, ext)))
        
    # Remove duplicates caused by case-insensitive Windows filesystem
    image_paths = list(set(image_paths))
    
    if not image_paths:
        logger.warning(f"No images found in {input_dir}")
        return
        
    for path in image_paths:
        process_single_image(path, output_dir, model, device, upsampler, macro_mode)
        
    logger.info("Pipeline execution finished successfully.")

if __name__ == "__main__":
    INPUT_DIR = "Data_Skin_with_Hair"
    OUTPUT_DIR = "pipeline_results"
    MODEL_PATH = "models/acne_unet_effb2_best.pth"
    
    MACRO_MODE = False
    run_pipeline(INPUT_DIR, OUTPUT_DIR, MODEL_PATH, MACRO_MODE)
