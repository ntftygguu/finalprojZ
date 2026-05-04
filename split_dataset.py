import random
import shutil
from pathlib import Path
from collections import defaultdict

SOURCE_DIR = Path("data/raw")
DEST_DIR   = Path("dataset_clean")

SPLIT = {"train": 0.7, "val": 0.15, "test": 0.15}
SEED = 42

LABEL_MAP = {
    "malignant": "cancer",
    "normal": "normal"
    # ❌ سيب benign خالص
}

VALID_EXT = (".jpg", ".png", ".jpeg")

random.seed(SEED)

# create folders
for split in SPLIT:
    for cls in ["cancer", "normal"]:
        (DEST_DIR / split / cls).mkdir(parents=True, exist_ok=True)

data = defaultdict(list)

# collect
for folder in SOURCE_DIR.iterdir():
    if folder.name not in LABEL_MAP:
        continue
    label = LABEL_MAP[folder.name]

    for img in folder.glob("*"):
        if img.suffix.lower() in VALID_EXT:
            data[label].append(img)

# split
for label, files in data.items():
    random.shuffle(files)

    n = len(files)
    train_end = int(n * SPLIT["train"])
    val_end   = train_end + int(n * SPLIT["val"])

    splits = {
        "train": files[:train_end],
        "val": files[train_end:val_end],
        "test": files[val_end:]
    }

    for split_name, items in splits.items():
        for file in items:
            shutil.copy(file, DEST_DIR / split_name / label / file.name)

print("✅ Done splitting dataset")