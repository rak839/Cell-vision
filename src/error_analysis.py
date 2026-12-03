
import json
import cv2
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

# --------------------------------------------------
# 1. PATHS AND SETTINGS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent

ANNOTATION_FILE = ROOT / "data/annotations/A172/test.json"
IMAGE_FOLDER = ROOT / "data/images/images/livecell_test_images"

MODEL_FILE = ROOT / "results/unet/best_unet.pth"
THRESHOLD_FILE = ROOT / "results/final_evaluation/threshold_comparison.csv"
METRICS_FILE = ROOT / "results/test_evaluation/test_image_metrics.csv"

OUTPUT = ROOT / "results/error_analysis"
OUTPUT.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 256
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", DEVICE)


# --------------------------------------------------
# 2. GET THE VALIDATION-SELECTED THRESHOLD
# --------------------------------------------------

threshold_df = pd.read_csv(THRESHOLD_FILE)

# Handle the actual column names in your CSV
threshold_df.columns = threshold_df.columns.str.strip().str.lower()

best_row = threshold_df.loc[
    threshold_df["dice"].idxmax()
]

THRESHOLD = float(best_row["threshold"])

print("Selected validation threshold:", THRESHOLD)
print("Validation Dice:", best_row["dice"])

print("Selected threshold:", THRESHOLD)


# --------------------------------------------------
# 3. DEFINE THE SAME U-NET ARCHITECTURE
# --------------------------------------------------

from unet_model import UNet

# --------------------------------------------------
# 4. LOAD MODEL
# --------------------------------------------------

model = UNet().to(DEVICE)

checkpoint = torch.load(
    MODEL_FILE,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(checkpoint)
model.eval()

print("Model loaded successfully.")


# --------------------------------------------------
# 5. LOAD TEST ANNOTATIONS AND MATCH IMAGES
# --------------------------------------------------

with open(ANNOTATION_FILE, "r") as f:
    coco = json.load(f)

image_lookup = {}

for path in IMAGE_FOLDER.rglob("*"):
    if path.suffix.lower() in [".tif", ".tiff"]:
        if path.name in image_lookup:
            raise ValueError(
                f"Duplicate image filename: {path.name}"
            )
        image_lookup[path.name] = path

annotations_by_image = {}

for ann in coco["annotations"]:
    annotations_by_image.setdefault(
        ann["image_id"], []
    ).append(ann)

records = []

for info in coco["images"]:
    filename = Path(info["file_name"]).name

    if filename not in image_lookup:
        raise FileNotFoundError(
            f"Missing test image: {filename}"
        )

    records.append({
        "info": info,
        "path": image_lookup[filename],
        "annotations": annotations_by_image.get(
            info["id"], []
        )
    })

print("Test images matched:", len(records))


# --------------------------------------------------
# 6. CREATE GROUND-TRUTH MASK
# --------------------------------------------------

def create_mask(record):

    info = record["info"]

    width = int(info["width"])
    height = int(info["height"])

    mask = np.zeros((height, width), dtype=np.uint8)

    for ann in record["annotations"]:

        segmentation = ann.get("segmentation", [])

        if isinstance(segmentation, dict):
            raise ValueError(
                "RLE annotation found. Polygon-only "
                "mask creation cannot process this annotation."
            )

        for polygon in segmentation:

            points = np.asarray(
                polygon,
                dtype=np.float32
            )

            if len(points) < 6:
                continue

            points = points.reshape(-1, 2)
            points = np.round(points).astype(np.int32)

            cv2.fillPoly(mask, [points], 1)

    return mask


# --------------------------------------------------
# 7. CALCULATE ERROR METRICS
# --------------------------------------------------

def calculate_metrics(pred, target):

    pred = pred.astype(bool)
    target = target.astype(bool)

    tp = np.logical_and(pred, target).sum()
    fp = np.logical_and(pred, ~target).sum()
    fn = np.logical_and(~pred, target).sum()

    dice = (2 * tp) / (2 * tp + fp + fn + 1e-8)
    iou = tp / (tp + fp + fn + 1e-8)

    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)

    total_pixels = pred.size

    false_positive_rate = fp / total_pixels
    false_negative_rate = fn / total_pixels

    return {
        "dice": dice,
        "iou": iou,
        "precision": precision,
        "recall": recall,
        "true_positive_pixels": int(tp),
        "false_positive_pixels": int(fp),
        "false_negative_pixels": int(fn),
        "false_positive_pixel_fraction": false_positive_rate,
        "false_negative_pixel_fraction": false_negative_rate
    }


# --------------------------------------------------
# 8. RUN INFERENCE AND COLLECT ERRORS
# --------------------------------------------------

results = []

with torch.no_grad():

    for index, record in enumerate(records):

        image = cv2.imread(
            str(record["path"]),
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:
            raise ValueError(
                f"Could not read {record['path']}"
            )

        gt_mask = create_mask(record)

        resized_image = cv2.resize(
            image,
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_AREA
        )

        resized_mask = cv2.resize(
            gt_mask,
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_NEAREST
        )

        image_tensor = torch.from_numpy(
            resized_image.astype(np.float32) / 255.0
        ).unsqueeze(0).unsqueeze(0).to(DEVICE)

        logits = model(image_tensor)

        probabilities = torch.sigmoid(logits)

        prediction = (
            probabilities[0, 0].cpu().numpy() >= THRESHOLD
        ).astype(np.uint8)

        target = resized_mask.astype(np.uint8)

        metrics = calculate_metrics(
            prediction,
            target
        )

        metrics["filename"] = record["path"].name

        results.append({
            "record": record,
            "image": resized_image,
            "target": target,
            "prediction": prediction,
            "metrics": metrics
        })

        if (index + 1) % 25 == 0:
            print(f"Processed {index + 1}/{len(records)} images")


# --------------------------------------------------
# 9. SAVE PER-IMAGE ERROR TABLE
# --------------------------------------------------

metrics_df = pd.DataFrame([
    item["metrics"] for item in results
])

metrics_df.to_csv(
    OUTPUT / "detailed_error_metrics.csv",
    index=False
)

print("\nDetailed metrics saved.")


# --------------------------------------------------
# 10. SELECT THE 10 WORST IMAGES
# --------------------------------------------------

worst_images = sorted(
    results,
    key=lambda item: item["metrics"]["dice"]
)[:10]

print("\nWorst-performing test images:")

for item in worst_images:
    print(
        item["metrics"]["filename"],
        "Dice:",
        round(item["metrics"]["dice"], 4)
    )


# --------------------------------------------------
# 11. VISUALISE FALSE POSITIVES AND FALSE NEGATIVES
# --------------------------------------------------

for number, item in enumerate(worst_images, start=1):

    image = item["image"]
    target = item["target"].astype(bool)
    prediction = item["prediction"].astype(bool)

    true_positive = target & prediction
    false_positive = ~target & prediction
    false_negative = target & ~prediction

    overlay = np.zeros(
        (IMAGE_SIZE, IMAGE_SIZE, 3),
        dtype=np.uint8
    )

    # Green = correct foreground prediction
    overlay[true_positive] = [0, 255, 0]

    # Red = false positive
    overlay[false_positive] = [255, 0, 0]

    # Blue = false negative
    overlay[false_negative] = [0, 0, 255]

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))

    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("Input image")

    axes[1].imshow(target, cmap="gray")
    axes[1].set_title("Ground truth")

    axes[2].imshow(prediction, cmap="gray")
    axes[2].set_title("U-Net prediction")

    axes[3].imshow(overlay)
    axes[3].set_title("Error overlay")

    for ax in axes:
        ax.axis("off")

    metrics = item["metrics"]

    plt.suptitle(
        f"{metrics['filename']} | "
        f"Dice: {metrics['dice']:.3f} | "
        f"IoU: {metrics['iou']:.3f}"
    )

    plt.tight_layout()

    plt.savefig(
        OUTPUT / f"worst_image_{number}.png",
        dpi=150
    )

    plt.close()


# --------------------------------------------------
# 12. PLOT DICE DISTRIBUTION
# --------------------------------------------------

dice_values = metrics_df["dice"]

plt.figure(figsize=(9, 5))

plt.hist(
    dice_values,
    bins=20,
    edgecolor="black"
)

plt.xlabel("Dice score")
plt.ylabel("Number of images")
plt.title("Distribution of Test-Set Dice Scores")

plt.tight_layout()

plt.savefig(
    OUTPUT / "dice_distribution.png",
    dpi=150
)

plt.close()


# --------------------------------------------------
# 13. COMPARE FALSE POSITIVE AND FALSE NEGATIVE RATES
# --------------------------------------------------

plt.figure(figsize=(10, 5))

plt.scatter(
    metrics_df["false_positive_pixel_fraction"],
    metrics_df["false_negative_pixel_fraction"],
    alpha=0.7
)

plt.xlabel("False-positive pixel fraction")
plt.ylabel("False-negative pixel fraction")
plt.title("False Positives vs False Negatives")

plt.tight_layout()

plt.savefig(
    OUTPUT / "false_positive_vs_false_negative.png",
    dpi=150
)

plt.close()


# --------------------------------------------------
# 14. SAVE SUMMARY
# --------------------------------------------------

summary = metrics_df[
    [
        "dice",
        "iou",
        "precision",
        "recall",
        "false_positive_pixel_fraction",
        "false_negative_pixel_fraction"
    ]
].mean()

summary.to_csv(
    OUTPUT / "error_analysis_summary.csv"
)

print("\n========== ERROR ANALYSIS COMPLETE ==========")
print(summary)

print("\nFiles saved in:", OUTPUT)
