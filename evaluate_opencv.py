
# ==========================================================
# CELLVISION PROJECT
# STEP 2: EVALUATING TRADITIONAL OPENCV SEGMENTATION
# Dataset: LIVECell - A172
# ==========================================================

import json
import cv2
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path
from collections import defaultdict

print("\nStarting OpenCV evaluation...")

# ----------------------------------------------------------
# 1. DEFINE PATHS
# ----------------------------------------------------------

annotation_path = Path("data/annotations/A172/train.json")

image_folder = Path(
    "data/images/images/livecell_train_val_images"
)

results_folder = Path("results")
results_folder.mkdir(exist_ok=True)

# ----------------------------------------------------------
# 2. LOAD ANNOTATIONS
# ----------------------------------------------------------

with open(annotation_path, "r") as file:
    data = json.load(file)

images = data["images"]
annotations = data["annotations"]

annotations_by_image = defaultdict(list)

for ann in annotations:
    annotations_by_image[ann["image_id"]].append(ann)

# ----------------------------------------------------------
# 3. MATCH IMAGE WITH ANNOTATIONS
# ----------------------------------------------------------

image_lookup = {
    path.name: path
    for path in image_folder.rglob("*.tif")
}

selected_image = None
selected_annotations = None

for info in images:

    filename = Path(info["file_name"]).name

    if filename in image_lookup:

        matching = annotations_by_image[info["id"]]

        if matching:
            selected_image = image_lookup[filename]
            selected_annotations = matching
            selected_info = info
            break

if selected_image is None:
    raise FileNotFoundError("No matching annotated image found.")

print("Selected image:", selected_image.name)

# ----------------------------------------------------------
# 4. LOAD IMAGE
# ----------------------------------------------------------

image = cv2.imread(str(selected_image))

if image is None:
    raise ValueError("Image could not be loaded.")

gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

height, width = gray.shape

# ----------------------------------------------------------
# 5. CREATE GROUND-TRUTH MASK
# ----------------------------------------------------------

ground_truth = np.zeros((height, width), dtype=np.uint8)

for ann in selected_annotations:

    segmentation = ann.get("segmentation", [])

    # Handle polygon annotations
    if isinstance(segmentation, list):

        for polygon in segmentation:

            points = np.array(
                polygon,
                dtype=np.float32
            ).reshape(-1, 2)

            points = np.round(points).astype(np.int32)

            if len(points) >= 3:
                cv2.fillPoly(
                    ground_truth,
                    [points],
                    255
                )

    else:
        raise ValueError(
            "RLE annotation encountered. "
            "We need an RLE decoder for this annotation format."
        )

ground_truth_binary = ground_truth > 0

print("Ground-truth cells:", len(selected_annotations))

# ----------------------------------------------------------
# 6. APPLY OPENCV SEGMENTATION
# ----------------------------------------------------------

blurred = cv2.GaussianBlur(
    gray,
    (5, 5),
    0
)

_, binary = cv2.threshold(
    blurred,
    0,
    255,
    cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
)

kernel = cv2.getStructuringElement(
    cv2.MORPH_ELLIPSE,
    (3, 3)
)

opened = cv2.morphologyEx(
    binary,
    cv2.MORPH_OPEN,
    kernel,
    iterations=2
)

predicted_mask = cv2.morphologyEx(
    opened,
    cv2.MORPH_CLOSE,
    kernel,
    iterations=2
)

predicted_binary = predicted_mask > 0

# ----------------------------------------------------------
# 7. CALCULATE PIXEL-LEVEL EVALUATION METRICS
# ----------------------------------------------------------

true_positive = np.logical_and(
    ground_truth_binary,
    predicted_binary
).sum()

false_positive = np.logical_and(
    ~ground_truth_binary,
    predicted_binary
).sum()

false_negative = np.logical_and(
    ground_truth_binary,
    ~predicted_binary
).sum()

epsilon = 1e-7

iou = true_positive / (
    true_positive + false_positive + false_negative + epsilon
)

dice = (2 * true_positive) / (
    2 * true_positive + false_positive + false_negative + epsilon
)

precision = true_positive / (
    true_positive + false_positive + epsilon
)

recall = true_positive / (
    true_positive + false_negative + epsilon
)

# ----------------------------------------------------------
# 8. ESTIMATE CELL COUNT
# ----------------------------------------------------------

contours, _ = cv2.findContours(
    predicted_mask,
    cv2.RETR_EXTERNAL,
    cv2.CHAIN_APPROX_SIMPLE
)

MIN_AREA = 50
MAX_AREA = 10000

detected_cells = [
    contour for contour in contours
    if MIN_AREA < cv2.contourArea(contour) < MAX_AREA
]

ground_truth_count = len(selected_annotations)
predicted_count = len(detected_cells)

count_error = abs(
    ground_truth_count - predicted_count
)

# ----------------------------------------------------------
# 9. PRINT RESULTS
# ----------------------------------------------------------

print("\n========== EVALUATION RESULTS ==========")

print("Ground-truth cells:", ground_truth_count)
print("Predicted cells:", predicted_count)
print("Absolute counting error:", count_error)

print("\nPixel-level metrics:")

print(f"IoU:       {iou:.4f}")
print(f"Dice:      {dice:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")

print("========================================")

# ----------------------------------------------------------
# 10. VISUALIZE COMPARISON
# ----------------------------------------------------------

original_rgb = cv2.cvtColor(
    image,
    cv2.COLOR_BGR2RGB
)

overlay = original_rgb.copy()

# Ground truth in green
overlay[ground_truth_binary] = (
    0.5 * overlay[ground_truth_binary]
    + 0.5 * np.array([0, 255, 0])
).astype(np.uint8)

# Predictions in red
overlay[predicted_binary] = (
    0.5 * overlay[predicted_binary]
    + 0.5 * np.array([255, 0, 0])
).astype(np.uint8)

plt.figure(figsize=(16, 10))

plt.subplot(2, 2, 1)
plt.imshow(original_rgb)
plt.title("Original Image")
plt.axis("off")

plt.subplot(2, 2, 2)
plt.imshow(ground_truth, cmap="gray")
plt.title("Ground-Truth Mask")
plt.axis("off")

plt.subplot(2, 2, 3)
plt.imshow(predicted_mask, cmap="gray")
plt.title("OpenCV Predicted Mask")
plt.axis("off")

plt.subplot(2, 2, 4)
plt.imshow(overlay)
plt.title("Comparison: Green = Ground Truth, Red = Prediction")
plt.axis("off")

plt.tight_layout()

# ----------------------------------------------------------
# 11. SAVE RESULTS
# ----------------------------------------------------------

cv2.imwrite(
    str(results_folder / "evaluation_ground_truth.png"),
    ground_truth
)

cv2.imwrite(
    str(results_folder / "evaluation_prediction.png"),
    predicted_mask
)

plt.savefig(
    str(results_folder / "opencv_evaluation.png"),
    dpi=300,
    bbox_inches="tight"
)

print("\nEvaluation completed!")
print("Evaluation images saved in results/")

plt.show()
