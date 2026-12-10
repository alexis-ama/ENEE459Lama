import numpy as np
import onnxruntime as ort
from PIL import Image, ImageFilter
import warnings
from scipy.ndimage import convolve, gaussian_filter

import cv2

MODEL_PATH = "version-RFB-320.onnx"

warnings.filterwarnings("ignore", category=UserWarning)

sess_options = ort.SessionOptions()
sess_options.log_severity_level = 3  

# 3. Use only available providers to prevent the provider fallback warning
desired_providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
available_providers = [p for p in desired_providers if p in ort.get_available_providers()]


def threshold_calculation(img: np.ndarray) -> int:
    # Step 1
    # img = np.array(img_in)
    
    if img.ndim != 2:
        raise(ValueError)
    elif img.size < 1:
        raise(ValueError)
    else:
        # Step 2
        num_pixels, bin_edges = np.histogram(img, bins = 256, range = (0, 256))

        total_pixels = img.size

        brightness_prob = num_pixels/total_pixels

        # Step 3
        backg = np.cumsum(brightness_prob)
        foreg = 1 - backg
        # t is index of backg and foreg
        # backg[t]: the fraction of pixels with intensity <= t
        # foreg[t]: the fraction with intensity > t

        # Step 4
        b_levels = np.arange(256)
        cum_bright_sum = np.cumsum(b_levels * brightness_prob)
        overall_avg = cum_bright_sum[-1]

        # Step 5
        mean_backg = np.divide(cum_bright_sum, backg, out = np.zeros(256), where = backg > 0)
        mean_foreg = np.divide(overall_avg - cum_bright_sum, foreg, out = np.zeros(256), where = foreg > 0)

        # Step 6
        btwn_var = backg * foreg * ((mean_backg - mean_foreg) ** 2)
        largest_var = int(np.argmax(btwn_var))
        return largest_var

def binarization_pipeline(image_path, output_path, smoothing, kernel_size) -> int:
    # pass

    # Step 1
    img = Image.open(image_path).convert("L") # 8-bit array and grayscale bc of convert

    # Step 2
    if smoothing > 0:
        img = img.filter(ImageFilter.GaussianBlur(smoothing))

    grayscale_img = np.array(img)

    # Step 3
    optimal_threshold = threshold_calculation(grayscale_img)

    foreg_mask = Image.fromarray(grayscale_img > optimal_threshold).convert("L")

    # Step 4
    opening_mask = foreg_mask.filter(ImageFilter.MinFilter(kernel_size)).filter(ImageFilter.MaxFilter(kernel_size))
    closing_mask = opening_mask.filter(ImageFilter.MaxFilter(kernel_size)).filter(ImageFilter.MinFilter(kernel_size))

    # Step 5
    closing_mask.save(output_path)
    return optimal_threshold



## TESTING
if __name__ == "__main__":
    pic = np.array(Image.open("face.jpg").convert("L"))
    print(f"calculated threshold: {threshold_calculation(pic)}")

    optimal_threshold = binarization_pipeline("face.jpg", "face_binary.jpg", 1, 3)
    print(f"pipeline threshold: {optimal_threshold}")

