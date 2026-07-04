import cv2
import numpy as np
import os
import glob
import matplotlib.pyplot as plt

# Hair removal function
def hair_grayscale_and_remove(image, kernel_size=11):

    # Convert to grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Blackhat transform: Dynamic kernel size based on macro mode
    kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (kernel_size, kernel_size))
    blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)

    # Threshold slightly stricter to ignore faint skin pores
    _, hair_mask = cv2.threshold(blackhat, 30, 255, cv2.THRESH_BINARY)
    
    # Light dilation to cover the hair edge completely
    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    hair_mask = cv2.dilate(hair_mask, dilate_kernel, iterations=1)

    # Inpainting with radius 3
    result = cv2.inpaint(image, hair_mask, 3, cv2.INPAINT_NS)

    # Hair density
    density = (np.sum(hair_mask > 0) / (hair_mask.shape[0] * hair_mask.shape[1])) * 100

    return gray, hair_mask, result, density


# PSNR and MSE calculation
def calculate_metrics(cleaned, ground_truth):
    mse = np.mean((cleaned - ground_truth) ** 2)
    if mse == 0:
        psnr = 100
    else:
        psnr = 20 * np.log10(255.0 / np.sqrt(mse))
    return mse, psnr


if __name__ == "__main__":
    # =======================================================
    # EDIT THESE PATHS TO MATCH YOUR LOCAL DATASET
    # =======================================================
    hair_path = "Data_Skin_with_Hair" 
    save_dir = "cleaned_images"
    
    os.makedirs(save_dir, exist_ok=True)
    hair_images = glob.glob(f"{hair_path}/**/*.jpg", recursive=True)

    if not hair_images:
        print(f"Please place your images inside a '{hair_path}' folder to test!")
    else:
        print("Total images:", len(hair_images))

        # Process images
        for hair_img_path in hair_images:   
            hair_img = cv2.imread(hair_img_path)
            if hair_img is None:
                print("Error loading:", hair_img_path)
                continue

            # Hair removal
            gray, hair_mask, result, density = hair_grayscale_and_remove(hair_img)

            # ---------------------------
            # Save only the cleaned image
            # ---------------------------
            filename = os.path.basename(hair_img_path)
            save_path = os.path.join(save_dir, filename)
            cv2.imwrite(save_path, result)

            print("Image:", filename)
            print(f"Hair Density: {density:.2f}%")
            print(f"Saved cleaned image to: {save_path}")
            print("------------------------------------------------")

        print(f"\nAll cleaned images have been saved to: '{save_dir}'")
