from google.colab import drive
drive.mount('/content/drive')

import os, glob, zipfile, time

# ✏️  Change ZIP_PATH if your file lives in a subfolder on Drive
ZIP_PATH    = '/content/drive/MyDrive/fer2013.zip'
EXTRACT_DIR = '/content/fer2013_data'         # fast local SSD
DRIVE_OUT   = '/content/drive/MyDrive/fer2013_output'

assert os.path.exists(ZIP_PATH), (
    f"ZIP not found: {ZIP_PATH}\n"
    f"   Check your Drive path or update ZIP_PATH above."
)
print(f"Found zip  ({os.path.getsize(ZIP_PATH)/1e6:.1f} MB)")

# Extract only once — skip if folder already exists
if os.path.exists(EXTRACT_DIR):
    print(f"{EXTRACT_DIR} already exists - skipping extraction.")
else:
    print(f"Extracting...")
    t0 = time.time()
    with zipfile.ZipFile(ZIP_PATH, 'r') as zf:
        zf.extractall(EXTRACT_DIR)
    print(f"Done in {time.time()-t0:.1f}s")

# Auto-detect train/ and test/ regardless of nesting depth
def find_split(root, split):
    for depth in range(4):
        hits = glob.glob(os.path.join(root, *(['*']*depth), split))
        hits = [h for h in hits if os.path.isdir(h)]
        if hits:
            return hits[0]
    return None

TRAIN_DIR = find_split(EXTRACT_DIR, 'train')
TEST_DIR  = find_split(EXTRACT_DIR, 'test')

assert TRAIN_DIR, f"'train/' not found inside {EXTRACT_DIR}"
assert TEST_DIR,  f"'test/'  not found inside {EXTRACT_DIR}"

# Create output folder on Drive (persists after session ends)
os.makedirs(DRIVE_OUT, exist_ok=True)
MODEL_SAVE_PATH = os.path.join(DRIVE_OUT, 'emotion_model.h5')
BEST_CKPT_PATH  = os.path.join(DRIVE_OUT, 'best_model_ckpt.h5')
PLOT_PATH       = os.path.join(DRIVE_OUT, 'training_history.png')
CM_PATH         = os.path.join(DRIVE_OUT, 'confusion_matrix.png')

CLASS_NAMES = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

print(f"\nDataset on local SSD:")
print(f"   Train : {TRAIN_DIR}")
print(f"   Test  : {TEST_DIR}")
print(f"\n{'Class':<12} {'Train':>8}  {'Test':>7}")
print("-" * 30)
for cls in CLASS_NAMES:
    tr = len(os.listdir(os.path.join(TRAIN_DIR, cls))) if os.path.isdir(os.path.join(TRAIN_DIR, cls)) else 0
    te = len(os.listdir(os.path.join(TEST_DIR,  cls))) if os.path.isdir(os.path.join(TEST_DIR,  cls)) else 0
    print(f"{cls:<12} {tr:>8,}  {te:>7,}")
print(f"\nOutputs -> {DRIVE_OUT}")

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet import preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix

SEED = 42
tf.random.set_seed(SEED)
np.random.seed(SEED)

gpus = tf.config.list_physical_devices('GPU')
print(f"TensorFlow : {tf.__version__}")
print(f"GPUs found : {len(gpus)}")
if not gpus:
    print("WARNING: No GPU. Go to Runtime -> Change runtime type -> T4 GPU")

IMG_SIZE        = 96     # Upsample from native 48×48 (128 gives richer spatial info → +2–4% acc)
BATCH_SIZE      = 64      # Lower to 32 if OOM
NUM_CLASSES     = 7

EPOCHS_PHASE1   = 30      # Backbone frozen — head only
LR_PHASE1       = 1e-3

EPOCHS_PHASE2   = 70      # Fine-tuning — top 40 backbone layers
LR_PHASE2       = 1e-5    # Must be very small to avoid destroying ImageNet weights
UNFREEZE_LAYERS = 80      # Increased from 20 — captures more task-specific high-level features

DROPOUT_RATE    = 0.40

train_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input,
    rotation_range     = 20,
    width_shift_range  = 0.15,
    height_shift_range = 0.15,
    shear_range        = 0.15,
    zoom_range         = 0.20,
    brightness_range   = [0.7, 1.3],
    horizontal_flip    = True,
    fill_mode          = 'nearest',
)

# Validation: NO augmentation
val_datagen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

train_gen = train_datagen.flow_from_directory(

    TRAIN_DIR,
    target_size = (IMG_SIZE, IMG_SIZE),
    color_mode  = 'rgb',           # Grayscale PNG → 3-channel automatically
    batch_size  = BATCH_SIZE,
    class_mode  = 'categorical',
    # classes= intentionally omitted — let Keras auto-detect from folder names
    # Forcing classes=CLASS_NAMES risks silent label mismatches if folder
    # order differs even slightly from our list.
    shuffle     = True,
    seed        = SEED,
)

val_gen = val_datagen.flow_from_directory(
    TEST_DIR,
    target_size = (IMG_SIZE, IMG_SIZE),
    color_mode  = 'rgb',
    batch_size  = BATCH_SIZE,
    class_mode  = 'categorical',
    # classes= intentionally omitted — same reason as train_gen above
    shuffle     = False,
)

# ── ✅ CHANGE #2 Safety Check — mappings MUST be identical ─────
# If they differ, labels are mismatched and training will fail silently.
print("Train mapping:", train_gen.class_indices)
print("Val   mapping:", val_gen.class_indices)
assert train_gen.class_indices == val_gen.class_indices, (
    "MISMATCH between train and val class indices!\n"
    "   This would cause the model to train on wrong labels.\n"
    "   Check that train/ and test/ folders contain the same class subfolders."
)
print("Class mappings match - safe to proceed.")
print(f"Train samples : {train_gen.samples:,}")
print(f"Val   samples : {val_gen.samples:,}")

# ── Class Weights (Fix imbalance) ─────────────────────────────
from sklearn.utils.class_weight import compute_class_weight
import numpy as np

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(train_gen.classes),
    y=train_gen.classes
)

class_weights = dict(enumerate(class_weights))

print("Class Weights:", class_weights)

train_gen.reset()
sample_imgs, sample_lbls = next(train_gen)

pixel_min = sample_imgs.min()
pixel_max = sample_imgs.max()
print(f"✅ Batch shape  : {sample_imgs.shape}")
print(f"   Pixel range  : [{pixel_min:.1f}, {pixel_max:.1f}]  ← should be ~[0, 255]")
print(f"   Label shape  : {sample_lbls.shape}")

if pixel_max <= 1.0:
    print("\nWARNING: Pixels are normalised to [0,1] - EfficientNet will get wrong inputs!")
    print("   Remove any 'rescale=1/255' from your ImageDataGenerator.")
else:
    print("\nPixel range is correct - EfficientNet will preprocess internally.")

# Show a small grid of sample images
fig, axes = plt.subplots(2, 5, figsize=(15, 6))
for i, ax in enumerate(axes.flatten()):
    ax.imshow(sample_imgs[i].astype('uint8'))
    ax.set_title(CLASS_NAMES[np.argmax(sample_lbls[i])], fontsize=9, fontweight='bold')
    ax.axis('off')
plt.suptitle('Sample Training Images (should look like normal face photos)',
             fontsize=12, fontweight='bold')
plt.tight_layout()
plt.show()

raw_weights = compute_class_weight(
    class_weight = 'balanced',
    classes      = np.unique(train_gen.classes),
    y            = train_gen.classes,
)
class_weight_dict = dict(enumerate(raw_weights))

print("Class weights (higher = rarer class):")
for idx, name in enumerate(CLASS_NAMES):
    print(f"  {idx}  {name:<10s}  →  {class_weight_dict[idx]:.4f}")

def build_model(num_classes: int, img_size: int, lr: float):
    inputs = layers.Input(shape=(img_size, img_size, 3), name='input_rgb')

    # ── ResNet50 backbone ──────────────────────────────────────
    # Preprocessing is handled by ImageDataGenerator
    backbone = ResNet50(
        include_top         = False,
        weights             = 'imagenet',
        input_tensor        = inputs,
    )
    backbone.trainable = False    # Freeze for Phase 1

    # ── Classification head ──────────────────────────────────────────
    x = backbone.output
    x = layers.GlobalAveragePooling2D(name='gap')(x)

    x = layers.BatchNormalization(name='bn_1')(x)
    x = layers.Dense(512, activation='relu', name='dense_512')(x)
    x = layers.Dropout(DROPOUT_RATE, name='drop_1')(x)

    x = layers.BatchNormalization(name='bn_2')(x)
    x = layers.Dense(256, activation='relu', name='dense_256')(x)
    x = layers.Dropout(DROPOUT_RATE / 2, name='drop_2')(x)

    outputs = layers.Dense(num_classes, activation='softmax', name='predictions')(x)

    model = Model(inputs=inputs, outputs=outputs, name='FER_ResNet50')
    model.compile(
        optimizer = keras.optimizers.Adam(learning_rate=lr),
        loss      = 'categorical_crossentropy',
        metrics   = ['accuracy'],
    )
    return model, backbone


model, backbone = build_model(NUM_CLASSES, IMG_SIZE, LR_PHASE1)

total_p     = model.count_params()
trainable_p = sum(np.prod(v.shape) for v in model.trainable_variables)
print(f"Total params    : {total_p:,}")
print(f"Trainable params: {trainable_p:,}  (head only — backbone frozen)")
model.summary(line_length=90)

def make_callbacks(patience_stop, patience_lr, min_lr):
    return [
        EarlyStopping(
            monitor              = 'val_accuracy',
            patience             = patience_stop,
            restore_best_weights = True,
            verbose              = 1,
        ),
        ReduceLROnPlateau(
            monitor   = 'val_loss',
            factor    = 0.5,
            patience  = patience_lr,
            min_lr    = min_lr,
            verbose   = 1,
        ),
        ModelCheckpoint(
            filepath       = BEST_CKPT_PATH,
            monitor        = 'val_accuracy',
            save_best_only = True,
            verbose        = 1,
        ),
    ]
print("═" * 65)
print("  PHASE 1 — Warm-up: training head only (backbone frozen)")
print("═" * 65)

history1 = model.fit(
    train_gen,
    epochs          = EPOCHS_PHASE1,
    validation_data = val_gen,
    class_weight    = class_weight_dict,
    callbacks       = make_callbacks(patience_stop=10, patience_lr=5, min_lr=1e-6),
    verbose         = 1,
)

best_p1 = max(history1.history['val_accuracy'])
print(f"\n✅ Phase 1 done  |  Best val accuracy: {best_p1 * 100:.2f}%")
print("\n" + "═" * 65)
print(f"  PHASE 2 — Fine-tuning: top {UNFREEZE_LAYERS} backbone layers")
print("═" * 65)

backbone.trainable = True

# Freeze everything except the last UNFREEZE_LAYERS
for layer in backbone.layers[:-UNFREEZE_LAYERS]:
    layer.trainable = False

# Always keep BatchNorm frozen during fine-tuning
for layer in backbone.layers:
    if isinstance(layer, layers.BatchNormalization):
        layer.trainable = False

model.compile(
    optimizer = keras.optimizers.Adam(learning_rate=LR_PHASE2),
    loss      = 'categorical_crossentropy',
    metrics   = ['accuracy'],
)

n_trainable = sum(1 for l in model.layers if l.trainable)
print(f"Trainable layers: {n_trainable} / {len(model.layers)}")

history2 = model.fit(
    train_gen,
    epochs          = EPOCHS_PHASE2,
    validation_data = val_gen,
    class_weight    = class_weight_dict,
    callbacks       = make_callbacks(patience_stop=15, patience_lr=5, min_lr=1e-7),
    verbose         = 1,
)

best_p2 = max(history2.history['val_accuracy'])
print(f"\n✅ Phase 2 done  |  Best val accuracy: {best_p2 * 100:.2f}%")

val_gen.reset()
final_loss, final_acc = model.evaluate(val_gen, verbose=1)

print("\n" + "═" * 50)
print("  ✅ FINAL RESULTS ON VALIDATION SET")
print("═" * 50)
print(f"  Validation Accuracy : {final_acc * 100:.2f}%")
print(f"  Validation Loss     : {final_loss:.4f}")
print("═" * 50)
model.save(MODEL_SAVE_PATH)
print(f"\nModel saved -> {MODEL_SAVE_PATH}")

def merge_histories(h1, h2):
    return {k: h1.history[k] + h2.history[k] for k in h1.history}

hist       = merge_histories(history1, history2)
ep_range   = range(1, len(hist['accuracy']) + 1)
phase1_len = len(history1.history['accuracy'])

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle('FER2013 — EfficientNetB0 Training History',
             fontsize=15, fontweight='bold')

ax1.plot(ep_range, [v*100 for v in hist['accuracy']],
         label='Train', linewidth=2, color='steelblue')
ax1.plot(ep_range, [v*100 for v in hist['val_accuracy']],
         label='Val', linewidth=2, color='darkorange', linestyle='--')
ax1.axvline(x=phase1_len, color='grey', linestyle=':', linewidth=1.5,
            label=f'Fine-tune start (ep {phase1_len})')
ax1.axhline(y=75, color='green', linestyle='--', linewidth=1, alpha=0.6, label='75% target')
ax1.set(title='Accuracy (%)', xlabel='Epoch', ylabel='Accuracy (%)')
ax1.set_ylim([0, 100])
ax1.legend(fontsize=9)
ax1.grid(alpha=0.3)

ax2.plot(ep_range, hist['loss'],     label='Train', linewidth=2, color='steelblue')
ax2.plot(ep_range, hist['val_loss'], label='Val',   linewidth=2, color='darkorange', linestyle='--')
ax2.axvline(x=phase1_len, color='grey', linestyle=':', linewidth=1.5,
            label=f'Fine-tune start (ep {phase1_len})')
ax2.set(title='Loss', xlabel='Epoch', ylabel='Loss')
ax2.legend(fontsize=9)
ax2.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(PLOT_PATH, dpi=150, bbox_inches='tight')
plt.show()
print(f"Training plot saved -> {PLOT_PATH}")

val_gen.reset()
y_prob = model.predict(val_gen, verbose=1)
y_pred = np.argmax(y_prob, axis=1)
y_true = val_gen.classes

print("\nPer-Class Classification Report:")
print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4))

cm      = confusion_matrix(y_true, y_pred)
cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues',
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
            linewidths=0.5, ax=ax, vmin=0, vmax=1)
ax.set_title('Normalised Confusion Matrix', fontsize=13, fontweight='bold')
ax.set_xlabel('Predicted')
ax.set_ylabel('True')
plt.tight_layout()
plt.savefig(CM_PATH, dpi=150, bbox_inches='tight')
plt.show()
print(f"Confusion matrix saved -> {CM_PATH}")
per_cls_acc = cm_norm.diagonal()
colors = ['#e74c3c','#8e44ad','#3498db','#2ecc71','#95a5a6','#e67e22','#1abc9c']

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(CLASS_NAMES, per_cls_acc * 100, color=colors, edgecolor='white')
ax.axhline(y=75, color='black', linestyle='--', linewidth=1, label='75% target')
for bar, acc in zip(bars, per_cls_acc):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
            f'{acc*100:.1f}%', ha='center', fontsize=10, fontweight='bold')
ax.set(title='Per-Emotion Accuracy', xlabel='Emotion', ylabel='Accuracy (%)')
ax.set_ylim([0, 115])
ax.legend()
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()
val_gen.reset()
imgs, lbls = next(val_gen)

n_show   = 12
preds    = model.predict(imgs[:n_show], verbose=0)
pred_cls = np.argmax(preds, axis=1)
true_cls = np.argmax(lbls[:n_show], axis=1)

fig, axes = plt.subplots(3, 4, figsize=(14, 10))
for i, ax in enumerate(axes.flatten()):
    ax.imshow(imgs[i].astype('uint8'))
    p_lbl = CLASS_NAMES[pred_cls[i]]
    t_lbl = CLASS_NAMES[true_cls[i]]
    conf  = preds[i][pred_cls[i]] * 100
    color = 'green' if pred_cls[i] == true_cls[i] else 'red'
    ax.set_title(f'Pred: {p_lbl} ({conf:.1f}%)\nTrue: {t_lbl}',
                 color=color, fontsize=9, fontweight='bold')
    ax.axis('off')

plt.suptitle('Predictions — Green=Correct  Red=Wrong', fontsize=12, fontweight='bold')
plt.tight_layout()
plt.show()
print("\n" + "=" * 55)
print("  TRAINING COMPLETE - SUMMARY")
print("=" * 55)
print(f"  Phase 1 best val accuracy : {best_p1  * 100:.2f}%")
print(f"  Phase 2 best val accuracy : {best_p2  * 100:.2f}%")
print(f"  Final   val accuracy      : {final_acc* 100:.2f}%")
print(f"  Final   val loss          : {final_loss:.4f}")
print("-" * 55)
print(f"  Model        -> {MODEL_SAVE_PATH}")
print(f"  Best ckpt    -> {BEST_CKPT_PATH}")
print(f"  History plot -> {PLOT_PATH}")
print(f"  Confusion    -> {CM_PATH}")
print("=" * 55)
