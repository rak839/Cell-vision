
# =====================================================
# PROJECT: Automated Cell Segmentation and Quantification
# VERSION 1: Traditional Computer Vision using OpenCV
# =====================================================

import cv2
import matplotlib.pyplot as plt
from pathlib import Path

# -----------------------------------------------------
# 1. LOAD MICROSCOPY IMAGE
# -----------------------------------------------------

print("\nStarting CellVision Project...")

folder = Path("data/images/images/livecell_train_val_images")

# Find all TIFF images, including images in subfolders
files = sorted(folder.rglob("*.tif"))

print("Total images found:", len(files))

if len(files) == 0:
    raise FileNotFoundError("No TIFF images found. Check your dataset path.")

# Select the first image
image_path = files[0]

image = cv2.imread(str(image_path))

if image is None:
    raise ValueError("Could not load microscopy image.")

print("Loaded image:", image_path.name)


# -----------------------------------------------------
# 2. CONVERT IMAGE TO GRAYSCALE
# -----------------------------------------------------

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

print("Grayscale conversion completed.")


# -----------------------------------------------------
# 3. IMAGE FILTERING - GAUSSIAN BLUR
# -----------------------------------------------------

blurred = cv2.GaussianBlur(gray, (5, 5), 0)

print("Gaussian blur completed.")


# -----------------------------------------------------
# 4. THRESHOLDING - SEPARATE CELLS FROM BACKGROUND
# -----------------------------------------------------

threshold_value, binary = cv2.threshold(
    blurred,
    0,
    255,
    cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
)

print("Threshold value:", threshold_value)


# -----------------------------------------------------
# 5. MORPHOLOGICAL OPERATIONS
# -----------------------------------------------------

kernel = cv2.getStructuringElement(
    cv2.MORPH_ELLIPSE,
    (3, 3)
)

# Remove small noise
opened = cv2.morphologyEx(
    binary,
    cv2.MORPH_OPEN,
    kernel,
    iterations=2
)

# Fill small gaps
cleaned = cv2.morphologyEx(
    opened,
    cv2.MORPH_CLOSE,
    kernel,
    iterations=2
)

print("Morphological operations completed.")


# -----------------------------------------------------
# 6. CONTOUR DETECTION
# -----------------------------------------------------

contours, hierarchy = cv2.findContours(
    cleaned,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

print("Total contours detected:", len(contours))


# -----------------------------------------------------
# 7. FILTER CONTOURS BY AREA
# -----------------------------------------------------

detected_cells = []

MIN_AREA = 50
MAX_AREA = 10000

for contour in contours:

    area = cv2.contourArea(contour)

    if MIN_AREA < area < MAX_AREA:
        detected_cells.append(contour)

cell_count = len(detected_cells)

print("Estimated number of cells:", cell_count)


# -----------------------------------------------------
# 8. DRAW DETECTED CELL BOUNDARIES
# -----------------------------------------------------

output = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

cv2.drawContours(
    output,
    detected_cells,
    -1,
    (0, 0, 255),
    2
)

print("Cell boundaries drawn.")


# -----------------------------------------------------
# 9. VISUALIZE RESULTS
# -----------------------------------------------------

output_rgb = cv2.cvtColor(output, cv2.COLOR_BGR2RGB)

plt.figure(figsize=(16, 10))

plt.subplot(2, 2, 1)
plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
plt.title("Original Microscopy Image")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(gray, cmap="gray")
plt.title("Grayscale Image")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(cleaned, cmap="gray")
plt.title("Processed Binary Image")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(output_rgb)
plt.title(f"Detected Cells: {cell_count}")
plt.axis("off")

plt.tight_layout()


# -----------------------------------------------------
# 10. SAVE RESULTS
# -----------------------------------------------------

results_folder = Path("results")
results_folder.mkdir(exist_ok=True)

cv2.imwrite(
    str(results_folder / "detected_cells.png"),
    output
)

cv2.imwrite(
    str(results_folder / "binary_mask.png"),
    cleaned
)

plt.savefig(
    str(results_folder / "cell_analysis.png"),
    dpi=300,
    bbox_inches="tight"
)

print("\nAnalysis completed!")
print("Results saved in the results folder.")

plt.show()
