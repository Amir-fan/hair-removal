# HAIR REMOVAL & ACNE DETECTION PIPELINE

## Definition:
This project is designed to run an end-to-end pipeline for detecting acne patches on skin images, while intelligently removing hair and preserving natural skin textures like pores. 

It uses a U-Net model (`acne_unet_effb2_best.pth`) for macro-level acne detection, and mathematical Morphological BlackHat transforms to perfectly isolate dark hair strands against lighter skin. After hair is removed via advanced inpainting, the cleaned patches are dynamically reconstructed into the original image and upscaled using Real-ESRGAN (`RealESRGAN_x4plus.pth`) for high-fidelity output. 

Every skin dataset has unique lighting and pore visibility, so the hair-removal threshold sensibility can be adjusted to suit different use cases.

## Usage:
```bash
python pipeline.py
```
Detects acne, removes hair, and upscales the final image. The input images should be placed in `Data_Skin_with_Hair/`, and the final high-resolution images will be output to `pipeline_results/`.

### Intelligent Hair Bypass (Skin Preservation)
Because true hairs are long dark strands, and skin pores are tiny dark dots, the algorithm uses a highly-tuned BlackHat threshold to differentiate them. 
- If a patch only contains clean skin and pores, the algorithm detects zero hairs and **automatically bypasses** the inpainting process, returning the 100% untouched, pristine skin patch.
- This ensures that your downstream skin analysis AI is not blocked by unnecessarily smudged skin textures.

### Customization & Parameters
All core parameters can be adjusted depending on your dataset characteristics. The default values are tuned to work very well on standard datasets.

- **Hair Detection Sensitivity:** In `hair_removal.py`, the threshold is currently set to `30` (`cv2.threshold(blackhat, 30, 255, cv2.THRESH_BINARY)`). 
  - *Increase* this value (e.g. `40`) if the algorithm is accidentally smudging faint freckles or pores.
  - *Decrease* this value (e.g. `15`) if the algorithm is missing very light, thin hairs.

- **Micro-Architecture:** The project has been fully decoupled from third-party library bloat. The pure mathematical logic for the upscaler is extracted directly into `rrdbnet.py` and `realesrgan_runner.py`, drastically improving performance and reducing codebase size by 50+ files.

## Results & Conclusion:
The results are incredibly clean for most skin datasets. For datasets requiring extreme sensitiveness, the BlackHat threshold can be manually tweaked. With all settings set up appropriately, the pipeline outputs ultra-high-resolution, acne-detected images with pristine skin texture and zero hair occlusion.
