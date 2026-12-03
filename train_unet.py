
# ============================================================
# CELLVISION PROJECT
# PHASE 3: DEEP LEARNING WITH U-NET
# Dataset: LIVECell - A172
# Task: Biomedical Image Segmentation
# ============================================================

import cv2
import json
import csv
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from pathlib import Path
from collections import defaultdict
from torch.utils.data import Dataset, DataLoader

# ============================================================
# 1. CONFIGURATION
# ============================================================

torch.manual_seed(42)
np.random.seed(42)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

IMAGE_SIZE = 256
BATCH_SIZE = 4
EPOCHS = 10
LEARNING_RATE = 0.001

TRAIN_LIMIT = 100
VAL_LIMIT = 20

BASE = Path("data")
IMAGE_FOLDER = BASE / "images/images/livecell_train_val_images"

TRAIN_JSON = BASE / "annotations/A172/train.json"
VAL_JSON = BASE / "annotations/A172/val.json"

RESULTS = Path("results/unet")
RESULTS.mkdir(parents=True, exist_ok=True)

print("Device:", DEVICE)

if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("Training on CPU.")

# ============================================================
# 2. FIND DATASET IMAGES
# ============================================================

print("\nFinding microscopy images...")

image_lookup = {
    path.name: path
    for path in IMAGE_FOLDER.rglob("*.tif")
}

print("Images available:", len(image_lookup))

# ============================================================
# 3. LOAD COCO ANNOTATIONS
# ============================================================

def load_coco(json_path):

    with open(json_path, "r") as file:
        data = json.load(file)

    grouped = defaultdict(list)

    for annotation in data["annotations"]:
        grouped[annotation["image_id"]].append(annotation)

    records = []

    for info in data["images"]:

        filename = Path(info["file_name"]).name

        if filename not in image_lookup:
            continue

        anns = grouped[info["id"]]

        if len(anns) == 0:
            continue

        records.append({
            "path": image_lookup[filename],
            "annotations": anns
        })

    return records


train_records = load_coco(TRAIN_JSON)
val_records = load_coco(VAL_JSON)

np.random.shuffle(train_records)
np.random.shuffle(val_records)

train_records = train_records[:TRAIN_LIMIT]
val_records = val_records[:VAL_LIMIT]

print("Training images:", len(train_records))
print("Validation images:", len(val_records))

if not train_records or not val_records:
    raise ValueError(
        "No matching training or validation images. "
        "Check your image and annotation paths."
    )

# ============================================================
# 4. GENERATE GROUND-TRUTH MASKS
# ============================================================

def create_mask(record, height, width):

    mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    for annotation in record["annotations"]:

        segmentation = annotation.get("segmentation", [])

        if not isinstance(segmentation, list):
            raise ValueError(
                "RLE annotation found. "
                "This version expects polygon annotations."
            )

        for polygon in segmentation:

            points = np.array(
                polygon,
                dtype=np.float32
            ).reshape(-1, 2)

            points = np.round(points).astype(np.int32)

            if len(points) >= 3:

                cv2.fillPoly(
                    mask,
                    [points],
                    1
                )

    return mask


# ============================================================
# 5. PYTORCH DATASET
# ============================================================

class CellDataset(Dataset):

    def __init__(self, records, augment=False):

        self.records = records
        self.augment = augment

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):

        record = self.records[index]

        image = cv2.imread(
            str(record["path"]),
            cv2.IMREAD_GRAYSCALE
        )

        if image is None:
            raise ValueError(
                f"Cannot load {record['path']}"
            )

        height, width = image.shape

        mask = create_mask(
            record,
            height,
            width
        )

        # Resize image and mask
        image = cv2.resize(
            image,
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_AREA
        )

        mask = cv2.resize(
            mask,
            (IMAGE_SIZE, IMAGE_SIZE),
            interpolation=cv2.INTER_NEAREST
        )

        # Basic augmentation
        if self.augment:

            if np.random.rand() > 0.5:
                image = np.fliplr(image).copy()
                mask = np.fliplr(mask).copy()

            if np.random.rand() > 0.5:
                image = np.flipud(image).copy()
                mask = np.flipud(mask).copy()

        # Normalize image
        image = image.astype(np.float32) / 255.0

        mask = (mask > 0).astype(np.float32)

        # Convert to PyTorch tensors
        image_tensor = torch.from_numpy(
            image.copy()
        ).unsqueeze(0)

        mask_tensor = torch.from_numpy(
            mask.copy()
        ).unsqueeze(0)

        return image_tensor, mask_tensor


# ============================================================
# 6. CREATE DATALOADERS
# ============================================================

train_dataset = CellDataset(
    train_records,
    augment=True
)

val_dataset = CellDataset(
    val_records,
    augment=False
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("\nDataset loaders created.")

# ============================================================
# 7. BUILD U-NET ARCHITECTURE
# ============================================================

class DoubleConv(nn.Module):

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.layers = nn.Sequential(

            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1
            ),

            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.layers(x)


class UNet(nn.Module):

    def __init__(self):

        super().__init__()

        self.pool = nn.MaxPool2d(2)

        # Encoder
        self.enc1 = DoubleConv(1, 16)
        self.enc2 = DoubleConv(16, 32)
        self.enc3 = DoubleConv(32, 64)
        self.enc4 = DoubleConv(64, 128)

        # Bottleneck
        self.bottleneck = DoubleConv(128, 256)

        # Decoder
        self.up4 = nn.ConvTranspose2d(
            256, 128, 2, stride=2
        )
        self.dec4 = DoubleConv(256, 128)

        self.up3 = nn.ConvTranspose2d(
            128, 64, 2, stride=2
        )
        self.dec3 = DoubleConv(128, 64)

        self.up2 = nn.ConvTranspose2d(
            64, 32, 2, stride=2
        )
        self.dec2 = DoubleConv(64, 32)

        self.up1 = nn.ConvTranspose2d(
            32, 16, 2, stride=2
        )
        self.dec1 = DoubleConv(32, 16)

        self.output = nn.Conv2d(
            16, 1, kernel_size=1
        )

    def forward(self, x):

        # Encoder
        e1 = self.enc1(x)

        e2 = self.enc2(
            self.pool(e1)
        )

        e3 = self.enc3(
            self.pool(e2)
        )

        e4 = self.enc4(
            self.pool(e3)
        )

        # Bottleneck
        b = self.bottleneck(
            self.pool(e4)
        )

        # Decoder with skip connections
        d4 = self.up4(b)
        d4 = self.dec4(
            torch.cat([d4, e4], dim=1)
        )

        d3 = self.up3(d4)
        d3 = self.dec3(
            torch.cat([d3, e3], dim=1)
        )

        d2 = self.up2(d3)
        d2 = self.dec2(
            torch.cat([d2, e2], dim=1)
        )

        d1 = self.up1(d2)
        d1 = self.dec1(
            torch.cat([d1, e1], dim=1)
        )

        return self.output(d1)


model = UNet().to(DEVICE)

print("\nU-Net model created.")
print("Parameters:", sum(
    p.numel() for p in model.parameters()
))

# ============================================================
# 8. LOSS FUNCTION AND OPTIMIZER
# ============================================================

bce_loss = nn.BCEWithLogitsLoss()

def dice_loss(logits, targets):

    probabilities = torch.sigmoid(logits)

    intersection = (
        probabilities * targets
    ).sum(dim=(1, 2, 3))

    denominator = (
        probabilities.sum(dim=(1, 2, 3))
        + targets.sum(dim=(1, 2, 3))
    )

    dice = (
        2 * intersection + 1e-7
    ) / (
        denominator + 1e-7
    )

    return 1 - dice.mean()


def combined_loss(logits, targets):

    return (
        bce_loss(logits, targets)
        + dice_loss(logits, targets)
    )


optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# ============================================================
# 9. EVALUATION METRICS
# ============================================================

def calculate_metrics(logits, targets):

    predictions = (
        torch.sigmoid(logits) > 0.5
    ).float()

    intersection = (
        predictions * targets
    ).sum()

    union = (
        predictions + targets
        - predictions * targets
    ).sum()

    dice = (
        2 * intersection + 1e-7
    ) / (
        predictions.sum()
        + targets.sum()
        + 1e-7
    )

    iou = (
        intersection + 1e-7
    ) / (
        union + 1e-7
    )

    return dice.item(), iou.item()


# ============================================================
# 10. TRAINING AND VALIDATION
# ============================================================

history = []

best_val_dice = -1

print("\nStarting U-Net training...")

for epoch in range(EPOCHS):

    # ---------------- TRAIN ----------------

    model.train()

    train_loss_total = 0

    for batch_images, batch_masks in train_loader:

        batch_images = batch_images.to(DEVICE)
        batch_masks = batch_masks.to(DEVICE)

        optimizer.zero_grad()

        predictions = model(batch_images)

        loss = combined_loss(
            predictions,
            batch_masks
        )

        loss.backward()

        optimizer.step()

        train_loss_total += loss.item()

    average_train_loss = (
        train_loss_total / len(train_loader)
    )

    # ---------------- VALIDATE ----------------

    model.eval()

    val_loss_total = 0
    val_dice_total = 0
    val_iou_total = 0

    with torch.no_grad():

        for batch_images, batch_masks in val_loader:

            batch_images = batch_images.to(DEVICE)
            batch_masks = batch_masks.to(DEVICE)

            predictions = model(batch_images)

            loss = combined_loss(
                predictions,
                batch_masks
            )

            dice, iou = calculate_metrics(
                predictions,
                batch_masks
            )

            val_loss_total += loss.item()
            val_dice_total += dice
            val_iou_total += iou

    average_val_loss = (
        val_loss_total / len(val_loader)
    )

    average_val_dice = (
        val_dice_total / len(val_loader)
    )

    average_val_iou = (
        val_iou_total / len(val_loader)
    )

    print(
        f"\nEpoch {epoch + 1}/{EPOCHS}"
    )

    print(
        f"Training Loss: {average_train_loss:.4f}"
    )

    print(
        f"Validation Loss: {average_val_loss:.4f}"
    )

    print(
        f"Validation Dice: {average_val_dice:.4f}"
    )

    print(
        f"Validation IoU: {average_val_iou:.4f}"
    )

    history.append({
        "Epoch": epoch + 1,
        "Train Loss": average_train_loss,
        "Validation Loss": average_val_loss,
        "Validation Dice": average_val_dice,
        "Validation IoU": average_val_iou
    })

    # Save best model
    if average_val_dice > best_val_dice:

        best_val_dice = average_val_dice

        torch.save(
            model.state_dict(),
            RESULTS / "best_unet.pth"
        )

        print("Best model saved!")

# ============================================================
# 11. SAVE TRAINING HISTORY
# ============================================================

with open(
    RESULTS / "training_history.csv",
    "w",
    newline=""
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=history[0].keys()
    )

    writer.writeheader()
    writer.writerows(history)

print("\nTraining history saved.")

# ============================================================
# 12. VISUALIZE TRAINING CURVES
# ============================================================

epochs = [row["Epoch"] for row in history]

train_losses = [
    row["Train Loss"] for row in history
]

val_losses = [
    row["Validation Loss"] for row in history
]

val_dice = [
    row["Validation Dice"] for row in history
]

plt.figure(figsize=(14, 5))

plt.subplot(1, 2, 1)

plt.plot(epochs, train_losses, label="Training Loss")
plt.plot(epochs, val_losses, label="Validation Loss")

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")
plt.legend()

plt.subplot(1, 2, 2)

plt.plot(epochs, val_dice, label="Validation Dice")

plt.xlabel("Epoch")
plt.ylabel("Dice Score")
plt.title("Validation Dice Score")
plt.legend()

plt.tight_layout()

plt.savefig(
    RESULTS / "training_curves.png",
    dpi=300
)

plt.show()

# ============================================================
# 13. LOAD BEST MODEL
# ============================================================

model.load_state_dict(
    torch.load(
        RESULTS / "best_unet.pth",
        map_location=DEVICE,
        weights_only=True
    )
)

model.eval()

# ============================================================
# 14. GENERATE PREDICTION VISUALIZATIONS
# ============================================================

for index in range(min(5, len(val_dataset))):

    test_image, true_mask = val_dataset[index]

    with torch.no_grad():

        prediction = model(
            test_image.unsqueeze(0).to(DEVICE)
        )

        predicted_mask = (
            torch.sigmoid(prediction)[0, 0]
            > 0.5
        ).cpu().numpy()

    original = test_image[0].numpy()

    actual = true_mask[0].numpy()

    plt.figure(figsize=(12, 4))

    plt.subplot(1, 3, 1)
    plt.imshow(original, cmap="gray")
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(actual, cmap="gray")
    plt.title("Ground Truth")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(predicted_mask, cmap="gray")
    plt.title("U-Net Prediction")
    plt.axis("off")

    plt.tight_layout()

    plt.savefig(
        RESULTS / f"prediction_{index + 1}.png",
        dpi=200
    )

    plt.close()

print("\n====================================")
print("U-NET TRAINING COMPLETED")
print("Best validation Dice:", best_val_dice)
print("Results folder:", RESULTS)
print("====================================")
