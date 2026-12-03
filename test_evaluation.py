
import json
import cv2
import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from torch.utils.data import Dataset, DataLoader

# --------------------------------------------------
# 1. PATHS AND SETTINGS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent

ANNOTATION_FILE = ROOT / "data/annotations/A172/test.json"
IMAGE_FOLDER = ROOT / "data/images/images/livecell_test_images"

MODEL_FILE = ROOT / "results/unet/best_unet.pth"
THRESHOLD_FILE = ROOT / "results/final_evaluation/threshold_comparison.csv"

OUTPUT = ROOT / "results/test_evaluation"
OUTPUT.mkdir(parents=True, exist_ok=True)

IMAGE_SIZE = 256
BATCH_SIZE = 4

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", DEVICE)


# --------------------------------------------------
# 2. LOAD THE SELECTED VALIDATION THRESHOLD
# --------------------------------------------------

threshold_df = pd.read_csv(THRESHOLD_FILE)

threshold_df.columns = threshold_df.columns.str.strip().str.lower()

best_row = threshold_df.loc[
    threshold_df["dice"].idxmax()
]

BEST_THRESHOLD = float(best_row["threshold"])

print("Selected validation threshold:", BEST_THRESHOLD)
print("Validation Dice:", best_row["dice"])

# --------------------------------------------------
# 3. DEFINE U-NET
# --------------------------------------------------
from unet_model import UNet
# --------------------------------------------------
# 4. LOAD TEST ANNOTATIONS
# --------------------------------------------------

with open(ANNOTATION_FILE, "r") as f:
    coco = json.load(f)

images_info = coco["images"]
annotations = coco["annotations"]

print("Test images in annotation file:", len(images_info))
print("Test annotations:", len(annotations))

# Match image files using their filenames.
image_paths = {}

for path in IMAGE_FOLDER.rglob("*"):
    if path.suffix.lower() in [".tif", ".tiff"]:
        if path.name in image_paths:
            raise ValueError(
                f"Duplicate image basename found: {path.name}"
            )
        image_paths[path.name] = path

records = []

for info in images_info:
    filename = Path(info["file_name"]).name

    if filename not in image_paths:
        raise FileNotFoundError(
            f"Could not find test image: {filename}"
        )

    records.append({
        "image_info": info,
        "image_path": image_paths[filename],
        "annotations": [
            ann for ann in annotations
            if ann["image_id"] == info["id"]
        ]
    })

print("Matched test images:", len(records))

if len(records) != len(images_info):
    raise ValueError("Not all test images were matched.")


# --------------------------------------------------
# 5. CREATE GROUND-TRUTH MASKS
# --------------------------------------------------

def create_mask(record):
    info = record["image_info"]

    width = int(info["width"])
    height = int(info["height"])

    mask = np.zeros((height, width), dtype=np.uint8)

    for ann in record["annotations"]:
        segmentation = ann.get("segmentation", [])

        if isinstance(segmentation, dict):
            raise ValueError(
                "RLE annotation detected. This script currently "
                "supports polygon annotations only."
            )

        for polygon in segmentation:
            points = np.array(polygon, dtype=np.float32)

            if len(points) < 6:
                continue

            points = points.reshape(-1, 2)
            points = np.round(points).astype(np.int32)

            cv2.fillPoly(mask, [points], 1)

    return mask


# --------------------------------------------------
# 6. TEST DATASET
# --------------------------------------------------

class TestDataset(Dataset):
    def __init__(self, records):
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]

        image = cv2.imread(
            str(record["image_path"]),
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:
            raise ValueError(
                f"Could not read {record['image_path']}"
            )

        gt_mask = create_mask(record)

        original_height, original_width = image.shape

        # Keep image and mask aligned.
        image_resized = cv2.resize(
            image,
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_AREA
        )

        mask_resized = cv2.resize(
            gt_mask,
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_NEAREST
        )

        image_tensor = torch.from_numpy(
            image_resized.astype(np.float32) / 255.0
        ).unsqueeze(0)

        mask_tensor = torch.from_numpy(
            mask_resized.astype(np.float32)
        ).unsqueeze(0)

        return (
            image_tensor,
            mask_tensor,
            record["image_path"].name,
            original_height,
            original_width
        )


test_dataset = TestDataset(records)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# --------------------------------------------------
# 7. LOAD TRAINED MODEL
# --------------------------------------------------

model = UNet().to(DEVICE)

checkpoint = torch.load(
    MODEL_FILE,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(checkpoint)
model.eval()

print("Trained U-Net loaded successfully.")


# --------------------------------------------------
# 8. EVALUATION METRICS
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

    return dice, iou, precision, recall


# --------------------------------------------------
# 9. RUN TEST EVALUATION
# --------------------------------------------------

all_results = []
saved_examples = 0

with torch.no_grad():

    for images, masks, filenames, heights, widths in test_loader:

        images = images.to(DEVICE)

        logits = model(images)
        probabilities = torch.sigmoid(logits)

        predictions = (
            probabilities >= BEST_THRESHOLD
        ).cpu().numpy()

        targets = masks.numpy()

        for i in range(len(filenames)):

            pred = predictions[i, 0]
            target = targets[i, 0]

            dice, iou, precision, recall = calculate_metrics(
                pred,
                target
            )

            all_results.append({
                "filename": filenames[i],
                "dice": dice,
                "iou": iou,
                "precision": precision,
                "recall": recall
            })

            # Save first five examples for visual inspection.
            if saved_examples < 5:

                fig, axes = plt.subplots(1, 3, figsize=(12, 4))

                axes[0].imshow(images[i, 0].cpu(), cmap="gray")
                axes[0].set_title("Input image")

                axes[1].imshow(target, cmap="gray")
                axes[1].set_title("Ground truth")

                axes[2].imshow(pred, cmap="gray")
                axes[2].set_title("U-Net prediction")

                for ax in axes:
                    ax.axis("off")

                plt.suptitle(
                    f"{filenames[i]} | Dice: {dice:.3f}"
                )

                plt.tight_layout()

                plt.savefig(
                    OUTPUT / f"test_example_{saved_examples + 1}.png",
                    dpi=150
                )

                plt.close()

                saved_examples += 1


# --------------------------------------------------
# 10. SAVE RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(all_results)

results_df.to_csv(
    OUTPUT / "test_image_metrics.csv",
    index=False
)

summary = results_df[
    ["dice", "iou", "precision", "recall"]
].mean()

summary_df = summary.to_frame(
    name="mean_test_score"
)

summary_df.to_csv(
    OUTPUT / "test_summary.csv"
)

print("\n========== FINAL TEST RESULTS ==========")

print("Number of test images:", len(results_df))
print("Validation-selected threshold:", BEST_THRESHOLD)

print("\nMean test metrics:")
print(summary)

print("\nResults saved to:", OUTPUT)


# --------------------------------------------------
# 11. PLOT TEST METRICS
# --------------------------------------------------

plt.figure(figsize=(9, 5))

plt.bar(
    ["Dice", "IoU", "Precision", "Recall"],
    [
        summary["dice"],
        summary["iou"],
        summary["precision"],
        summary["recall"]
    ]
)

plt.ylim(0, 1)
plt.ylabel("Score")
plt.title("U-Net Performance on Unseen LIVECell Test Data")

plt.tight_layout()

plt.savefig(
    OUTPUT / "test_metrics.png",
    dpi=150
)

plt.show()

print("\nTEST EVALUATION COMPLETED.")
