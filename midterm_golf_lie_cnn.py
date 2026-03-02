import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

import tensorflow as tf

# ----------------------------
# Config
# ----------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

DATA_DIR = Path("golf_lie_dataset")  # will be created next to this file
IMG_SIZE = 96                        # 96x96 looks a bit nicer than 64
CLASSES = ["fairway", "rough", "bunker"]

N_TRAIN_PER_CLASS = 800
N_VAL_PER_CLASS   = 150
N_TEST_PER_CLASS  = 150

BATCH_SIZE = 32
EPOCHS = 10


# ----------------------------
# Helpers: textures + ball
# ----------------------------
def clamp01(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0.0, 1.0)

def add_noise(arr01: np.ndarray, sigma: float) -> np.ndarray:
    noise = np.random.normal(0.0, sigma, arr01.shape).astype(np.float32)
    return clamp01(arr01 + noise)

def make_fairway_texture(size: int) -> Image.Image:
    """Green-ish with subtle stripes."""
    h = w = size
    base = np.zeros((h, w, 3), dtype=np.float32)

    # green base
    base[..., 0] = 0.15
    base[..., 1] = 0.55
    base[..., 2] = 0.18

    # stripes
    stripe_w = random.randint(8, 14)
    for x in range(0, w, stripe_w):
        factor = random.uniform(0.92, 1.08)
        base[:, x:x + stripe_w, :] *= factor

    # mild noise
    base = add_noise(base, sigma=random.uniform(0.02, 0.06))

    img = Image.fromarray((base * 255).astype(np.uint8), mode="RGB")
    if random.random() < 0.4:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.2, 0.8)))
    return img

def make_rough_texture(size: int) -> Image.Image:
    """Darker green with heavier noise and 'tuft' speckles."""
    h = w = size
    base = np.zeros((h, w, 3), dtype=np.float32)
    base[..., 0] = 0.10
    base[..., 1] = 0.42
    base[..., 2] = 0.12

    base = add_noise(base, sigma=random.uniform(0.05, 0.10))

    img = Image.fromarray((base * 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)

    # add tuft dots
    for _ in range(random.randint(250, 550)):
        x = random.randint(0, w - 1)
        y = random.randint(0, h - 1)
        c = (
            random.randint(10, 60),
            random.randint(70, 140),
            random.randint(10, 60),
        )
        draw.point((x, y), fill=c)

    if random.random() < 0.6:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 1.0)))
    return img

def make_bunker_texture(size: int) -> Image.Image:
    """Sand/beige with grain + faint rake lines."""
    h = w = size
    base = np.zeros((h, w, 3), dtype=np.float32)
    base[..., 0] = 0.78
    base[..., 1] = 0.72
    base[..., 2] = 0.55

    base = add_noise(base, sigma=random.uniform(0.04, 0.09))
    img = Image.fromarray((base * 255).astype(np.uint8), mode="RGB")
    draw = ImageDraw.Draw(img)

    # faint rake lines
    if random.random() < 0.75:
        spacing = random.randint(7, 12)
        angle = random.uniform(-20, 20)
        # Draw diagonal-ish lines by stepping through y
        for y in range(-size, size * 2, spacing):
            # line endpoints with a simple rotation-ish offset
            x0 = 0
            y0 = int(y + angle)
            x1 = size
            y1 = int(y - angle)
            col = (random.randint(170, 210), random.randint(160, 200), random.randint(120, 165))
            draw.line((x0, y0, x1, y1), fill=col, width=1)

    # extra grain speckles
    for _ in range(random.randint(200, 450)):
        x = random.randint(0, w - 1)
        y = random.randint(0, h - 1)
        col = (
            random.randint(160, 220),
            random.randint(150, 210),
            random.randint(110, 180),
        )
        draw.point((x, y), fill=col)

    if random.random() < 0.5:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.2, 0.8)))
    return img

def draw_golf_ball(img: Image.Image) -> Image.Image:
    """Draw a ball with a slight shadow and dimples."""
    w, h = img.size
    draw = ImageDraw.Draw(img)

    # ball size + position
    r = random.randint(int(w * 0.10), int(w * 0.16))
    cx = random.randint(r + 6, w - r - 6)
    cy = random.randint(r + 10, h - r - 6)

    # shadow
    shadow_offset = (random.randint(2, 5), random.randint(2, 6))
    shadow_r = int(r * random.uniform(0.95, 1.15))
    shadow_bbox = [cx - shadow_r + shadow_offset[0], cy - int(shadow_r * 0.6) + shadow_offset[1],
                   cx + shadow_r + shadow_offset[0], cy + int(shadow_r * 0.6) + shadow_offset[1]]
    shadow_col = (0, 0, 0, random.randint(40, 80))
    # RGBA overlay for shadow
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay)
    od.ellipse(shadow_bbox, fill=shadow_col)
    overlay = overlay.filter(ImageFilter.GaussianBlur(radius=random.uniform(1.5, 3.0)))
    img = Image.alpha_composite(img.convert("RGBA"), overlay).convert("RGB")
    draw = ImageDraw.Draw(img)

    # ball body
    ball_bbox = [cx - r, cy - r, cx + r, cy + r]
    ball_color = (245, 245, 245)
    draw.ellipse(ball_bbox, fill=ball_color)

    # highlight
    hl_r = int(r * 0.35)
    hl_bbox = [cx - int(r * 0.55), cy - int(r * 0.55), cx - int(r * 0.55) + hl_r, cy - int(r * 0.55) + hl_r]
    draw.ellipse(hl_bbox, fill=(255, 255, 255))

    # dimples
    dimple_count = random.randint(18, 35)
    for _ in range(dimple_count):
        dx = random.randint(cx - int(r * 0.7), cx + int(r * 0.7))
        dy = random.randint(cy - int(r * 0.7), cy + int(r * 0.7))
        if (dx - cx) ** 2 + (dy - cy) ** 2 <= (r * 0.78) ** 2:
            rr = random.randint(1, 2)
            col = (225, 225, 225)
            draw.ellipse([dx - rr, dy - rr, dx + rr, dy + rr], fill=col)

    # tiny blur sometimes
    if random.random() < 0.35:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.2, 0.6)))

    return img

def make_golf_lie_image(label: str, size: int) -> Image.Image:
    if label == "fairway":
        img = make_fairway_texture(size)
    elif label == "rough":
        img = make_rough_texture(size)
    elif label == "bunker":
        img = make_bunker_texture(size)
    else:
        raise ValueError(f"Unknown label: {label}")

    img = draw_golf_ball(img)

    # global noise/brightness jitter
    arr = np.array(img).astype(np.float32) / 255.0
    arr = add_noise(arr, sigma=random.uniform(0.00, 0.03))
    arr = clamp01(arr * random.uniform(0.92, 1.08))
    img = Image.fromarray((arr * 255).astype(np.uint8), mode="RGB")
    return img


# ----------------------------
# Dataset writing
# ----------------------------
def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def write_split(split: str, label: str, n: int):
    out_dir = DATA_DIR / split / label
    ensure_dir(out_dir)
    for i in range(n):
        img = make_golf_lie_image(label, IMG_SIZE)
        img.save(out_dir / f"{label}_{i:05d}.png")

def create_dataset_if_needed():
    train_dir = DATA_DIR / "train"
    if train_dir.exists() and len(list(train_dir.rglob("*.png"))) > 0:
        print(f"[OK] Dataset already exists at: {DATA_DIR.resolve()}")
        return

    print(f"[INFO] Creating dataset at: {DATA_DIR.resolve()}")
    for split, n in [("train", N_TRAIN_PER_CLASS), ("val", N_VAL_PER_CLASS), ("test", N_TEST_PER_CLASS)]:
        for label in CLASSES:
            write_split(split, label, n)

    print("[OK] Dataset created.")
    print(f"Structure: {DATA_DIR}/train|val|test/<class>/*.png")


# ----------------------------
# CNN
# ----------------------------
def load_datasets():
    train_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR / "train",
        labels="inferred",
        label_mode="int",
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=SEED,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR / "val",
        labels="inferred",
        label_mode="int",
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=SEED,
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        DATA_DIR / "test",
        labels="inferred",
        label_mode="int",
        image_size=(IMG_SIZE, IMG_SIZE),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    class_names = train_ds.class_names
    print("[INFO] Class names:", class_names)

    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().prefetch(AUTOTUNE)
    val_ds = val_ds.cache().prefetch(AUTOTUNE)
    test_ds = test_ds.cache().prefetch(AUTOTUNE)
    return train_ds, val_ds, test_ds, class_names

def build_cnn(num_classes: int):
    data_aug = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.10),
        tf.keras.layers.RandomZoom(0.10),
    ])

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)),
        tf.keras.layers.Rescaling(1.0 / 255.0),
        data_aug,

        tf.keras.layers.Conv2D(16, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling2D(),

        tf.keras.layers.Conv2D(32, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling2D(),

        tf.keras.layers.Conv2D(64, 3, padding="same", activation="relu"),
        tf.keras.layers.MaxPooling2D(),

        tf.keras.layers.Dropout(0.25),
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.25),
        tf.keras.layers.Dense(num_classes, activation="softmax"),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model

def train_and_evaluate():
    train_ds, val_ds, test_ds, class_names = load_datasets()
    model = build_cnn(len(class_names))
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=3, restore_best_weights=True)
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=2,
    )

    test_loss, test_acc = model.evaluate(test_ds, verbose=0)
    print(f"\n[RESULT] Test Accuracy: {test_acc:.4f} | Test Loss: {test_loss:.4f}")

    model_path = Path("cnn_golf_lie_model.keras")
    model.save(model_path)
    print(f"[OK] Saved model to: {model_path.resolve()}")

    # Save basic results (useful for your PDF)
    with open("results.txt", "w", encoding="utf-8") as f:
        f.write("Project: Golf Ball Lie Classification (Synthetic Dataset)\n")
        f.write(f"Classes: {class_names}\n")
        f.write(f"Image size: {IMG_SIZE}x{IMG_SIZE}\n")
        f.write(f"Train/Val/Test per class: {N_TRAIN_PER_CLASS}/{N_VAL_PER_CLASS}/{N_TEST_PER_CLASS}\n")
        f.write(f"Max epochs: {EPOCHS}\n")
        f.write(f"Test accuracy: {test_acc:.6f}\n")
        f.write(f"Test loss: {test_loss:.6f}\n")
    print("[OK] Wrote results.txt")

def main():
    create_dataset_if_needed()
    train_and_evaluate()

if __name__ == "__main__":
    main()
