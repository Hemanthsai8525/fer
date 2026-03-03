"""
train.py
--------
Local training script for Facial Emotion Recognition (FER2013).
Equivalent to train_colab.py but runs on your local machine.

Usage
─────
    python train.py --data path/to/fer2013 --output emotion_model.h5

Dataset structure expected:
    fer2013/
    ├── train/
    │   ├── angry/
    │   ├── disgust/
    │   ├── fear/
    │   ├── happy/
    │   ├── neutral/
    │   ├── sad/
    │   └── surprise/
    └── test/
        └── (same structure)

Notes
─────
• Uses EfficientNetB0 with ImageNet weights (transfer learning).
• Two-phase training: frozen backbone → fine-tune top layers.
• Class weights applied to handle FER2013 imbalance (disgust ~440 vs happy ~8k).
• Raw [0,255] pixels fed to backbone — EfficientNet preprocesses internally.
  DO NOT add rescale=1/255; it will break the model.
"""

import os
import argparse
import glob
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, Model
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.callbacks import (
    EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
)
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import classification_report, confusion_matrix

# ── Reproducibility ───────────────────────────────────────────────
SEED = 42
tf.random.set_seed(SEED)
np.random.seed(SEED)

# ── Class names (alphabetical = Keras auto-detection order) ───────
CLASS_NAMES = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']


# ─────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────

def find_split(root: str, split: str) -> str | None:
    """Locate train/ or test/ directory regardless of nesting."""
    for depth in range(4):
        hits = glob.glob(os.path.join(root, *(['*'] * depth), split))
        hits = [h for h in hits if os.path.isdir(h)]
        if hits:
            return hits[0]
    return None


def build_model(num_classes: int, img_size: int, lr: float):
    """
    EfficientNetB0 transfer-learning model.

    KEY: No manual Rescaling layer — EfficientNetB0 with imagenet weights
    includes its own internal normalisation (pixels [0,255] → correct range).
    Adding a second rescaling layer was the cause of ~23% accuracy bug.
    """
    inputs = layers.Input(shape=(img_size, img_size, 3), name='input_rgb')

    backbone = EfficientNetB0(
        include_top       = False,
        weights           = 'imagenet',
        input_tensor      = inputs,
        drop_connect_rate = 0.2,
    )
    backbone.trainable = False   # Freeze for Phase 1

    x = backbone.output
    x = layers.GlobalAveragePooling2D(name='gap')(x)
    x = layers.BatchNormalization(name='bn_1')(x)
    x = layers.Dense(512, activation='relu', name='dense_512')(x)
    x = layers.Dropout(0.40, name='drop_1')(x)
    x = layers.BatchNormalization(name='bn_2')(x)
    x = layers.Dense(256, activation='relu', name='dense_256')(x)
    x = layers.Dropout(0.20, name='drop_2')(x)
    outputs = layers.Dense(num_classes, activation='softmax', name='predictions')(x)

    model = Model(inputs=inputs, outputs=outputs, name='FER_EfficientNetB0')
    model.compile(
        optimizer = keras.optimizers.Adam(learning_rate=lr),
        loss      = 'categorical_crossentropy',
        metrics   = ['accuracy'],
    )
    return model, backbone


def make_callbacks(ckpt_path: str, patience_stop: int, patience_lr: int, min_lr: float):
    return [
        EarlyStopping(
            monitor              = 'val_accuracy',
            patience             = patience_stop,
            restore_best_weights = True,
            verbose              = 1,
        ),
        ReduceLROnPlateau(
            monitor  = 'val_loss',
            factor   = 0.5,
            patience = patience_lr,
            min_lr   = min_lr,
            verbose  = 1,
        ),
        ModelCheckpoint(
            filepath       = ckpt_path,
            monitor        = 'val_accuracy',
            save_best_only = True,
            verbose        = 1,
        ),
    ]


# ─────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='Train FER model locally')
    parser.add_argument('--data',       default='fer2013',          help='Root folder of FER2013 dataset')
    parser.add_argument('--output',     default='emotion_model.h5', help='Output model path')
    parser.add_argument('--img-size',   type=int, default=96,       help='Input image size (default: 96)')
    parser.add_argument('--batch-size', type=int, default=32,       help='Batch size (lower if OOM)')
    parser.add_argument('--epochs1',    type=int, default=30,       help='Phase 1 epochs (frozen backbone)')
    parser.add_argument('--epochs2',    type=int, default=50,       help='Phase 2 epochs (fine-tuning)')
    parser.add_argument('--unfreeze',   type=int, default=40,       help='Number of backbone layers to unfreeze')
    args = parser.parse_args()

    IMG_SIZE    = args.img_size
    BATCH_SIZE  = args.batch_size
    NUM_CLASSES = 7
    CKPT_PATH   = args.output.replace('.h5', '_best_ckpt.h5')

    # ── GPU setup ─────────────────────────────────────────────────
    for gpu in tf.config.list_physical_devices('GPU'):
        tf.config.experimental.set_memory_growth(gpu, True)
    gpus = tf.config.list_physical_devices('GPU')
    print(f"TensorFlow : {tf.__version__}")
    print(f"GPUs found : {len(gpus)}  {'✅ GPU training' if gpus else '⚠️  CPU only (will be slow)'}")

    # ── Locate dataset splits ──────────────────────────────────────
    train_dir = find_split(args.data, 'train')
    test_dir  = find_split(args.data, 'test')
    assert train_dir, f"❌ 'train/' not found inside {args.data}"
    assert test_dir,  f"❌ 'test/'  not found inside {args.data}"
    print(f"\n📂 Train : {train_dir}")
    print(f"📂 Test  : {test_dir}")

    # ── Data generators ────────────────────────────────────────────
    # ⚠️  NO rescale — EfficientNet handles pixel normalisation internally
    train_datagen = ImageDataGenerator(
        rotation_range     = 20,
        width_shift_range  = 0.15,
        height_shift_range = 0.15,
        shear_range        = 0.15,
        zoom_range         = 0.20,
        brightness_range   = [0.7, 1.3],
        horizontal_flip    = True,
        fill_mode          = 'nearest',
    )
    val_datagen = ImageDataGenerator()   # No augmentation, no rescale

    train_gen = train_datagen.flow_from_directory(
        train_dir,
        target_size = (IMG_SIZE, IMG_SIZE),
        color_mode  = 'rgb',
        batch_size  = BATCH_SIZE,
        class_mode  = 'categorical',
        shuffle     = True,
        seed        = SEED,
    )
    val_gen = val_datagen.flow_from_directory(
        test_dir,
        target_size = (IMG_SIZE, IMG_SIZE),
        color_mode  = 'rgb',
        batch_size  = BATCH_SIZE,
        class_mode  = 'categorical',
        shuffle     = False,
    )

    # Safety check
    print(f"\nTrain class mapping : {train_gen.class_indices}")
    print(f"Val   class mapping : {val_gen.class_indices}")
    assert train_gen.class_indices == val_gen.class_indices, \
        "❌ Class index mismatch between train and val!"
    print(f"✅ Mappings match | Train: {train_gen.samples:,}  Val: {val_gen.samples:,}")

    # ── Class weights ─────────────────────────────────────────────
    raw_weights = compute_class_weight(
        class_weight = 'balanced',
        classes      = np.unique(train_gen.classes),
        y            = train_gen.classes,
    )
    class_weight_dict = dict(enumerate(raw_weights))
    print("\nClass weights:")
    for idx, name in enumerate(CLASS_NAMES):
        print(f"  {idx}  {name:<10s}  →  {class_weight_dict[idx]:.4f}")

    # ── Build model ───────────────────────────────────────────────
    model, backbone = build_model(NUM_CLASSES, IMG_SIZE, lr=1e-3)
    print(f"\nTotal params    : {model.count_params():,}")
    model.summary(line_length=90)

    # ════════════════════════════════════════════════════════════════
    # PHASE 1 — Warm-up (backbone frozen, head only)
    # ════════════════════════════════════════════════════════════════
    print("\n" + "═" * 65)
    print("  PHASE 1 — Warm-up: training head only (backbone frozen)")
    print("═" * 65)

    history1 = model.fit(
        train_gen,
        epochs          = args.epochs1,
        validation_data = val_gen,
        class_weight    = class_weight_dict,
        callbacks       = make_callbacks(CKPT_PATH, patience_stop=10, patience_lr=5, min_lr=1e-6),
        verbose         = 1,
    )
    best_p1 = max(history1.history['val_accuracy'])
    print(f"\n✅ Phase 1 done  |  Best val accuracy: {best_p1 * 100:.2f}%")

    # ════════════════════════════════════════════════════════════════
    # PHASE 2 — Fine-tuning (unfreeze top N backbone layers)
    # ════════════════════════════════════════════════════════════════
    print("\n" + "═" * 65)
    print(f"  PHASE 2 — Fine-tuning: top {args.unfreeze} backbone layers")
    print("═" * 65)

    backbone.trainable = True
    for layer in backbone.layers[:-args.unfreeze]:
        layer.trainable = False
    # Always keep BatchNorm frozen (prevents training collapse on small dataset)
    for layer in backbone.layers:
        if isinstance(layer, layers.BatchNormalization):
            layer.trainable = False

    model.compile(
        optimizer = keras.optimizers.Adam(learning_rate=1e-5),
        loss      = 'categorical_crossentropy',
        metrics   = ['accuracy'],
    )

    history2 = model.fit(
        train_gen,
        epochs          = args.epochs2,
        validation_data = val_gen,
        class_weight    = class_weight_dict,
        callbacks       = make_callbacks(CKPT_PATH, patience_stop=15, patience_lr=5, min_lr=1e-7),
        verbose         = 1,
    )
    best_p2 = max(history2.history['val_accuracy'])
    print(f"\n✅ Phase 2 done  |  Best val accuracy: {best_p2 * 100:.2f}%")

    # ── Final evaluation ──────────────────────────────────────────
    val_gen.reset()
    final_loss, final_acc = model.evaluate(val_gen, verbose=1)
    print("\n" + "═" * 50)
    print("  FINAL RESULTS ON VALIDATION SET")
    print("═" * 50)
    print(f"  Validation Accuracy : {final_acc * 100:.2f}%")
    print(f"  Validation Loss     : {final_loss:.4f}")
    print("═" * 50)

    # ── Save ──────────────────────────────────────────────────────
    model.save(args.output)
    print(f"\n💾 Model saved → {os.path.abspath(args.output)}")

    # ── Training curves ───────────────────────────────────────────
    hist = {k: history1.history[k] + history2.history[k] for k in history1.history}
    ep   = range(1, len(hist['accuracy']) + 1)
    p1   = len(history1.history['accuracy'])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle('FER2013 — EfficientNetB0 Training History', fontsize=13, fontweight='bold')

    ax1.plot(ep, [v*100 for v in hist['accuracy']],     label='Train', color='steelblue')
    ax1.plot(ep, [v*100 for v in hist['val_accuracy']], label='Val',   color='darkorange', linestyle='--')
    ax1.axvline(x=p1, color='grey', linestyle=':', label=f'Fine-tune (ep {p1})')
    ax1.axhline(y=75, color='green', linestyle='--', alpha=0.5, label='75% target')
    ax1.set(title='Accuracy', xlabel='Epoch', ylabel='Accuracy (%)')
    ax1.set_ylim([0, 100]); ax1.legend(); ax1.grid(alpha=0.3)

    ax2.plot(ep, hist['loss'],     label='Train', color='steelblue')
    ax2.plot(ep, hist['val_loss'], label='Val',   color='darkorange', linestyle='--')
    ax2.axvline(x=p1, color='grey', linestyle=':')
    ax2.set(title='Loss', xlabel='Epoch', ylabel='Loss')
    ax2.legend(); ax2.grid(alpha=0.3)

    plot_path = args.output.replace('.h5', '_history.png')
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"📊 Training plot saved → {plot_path}")

    # ── Per-class report ──────────────────────────────────────────
    val_gen.reset()
    y_prob = model.predict(val_gen, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)
    y_true = val_gen.classes
    print("\nPer-Class Report:")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=4))

    print("\n" + "═" * 55)
    print("  🎉 TRAINING COMPLETE")
    print("═" * 55)
    print(f"  Phase 1 best val accuracy : {best_p1  * 100:.2f}%")
    print(f"  Phase 2 best val accuracy : {best_p2  * 100:.2f}%")
    print(f"  Final   val accuracy      : {final_acc * 100:.2f}%")
    print(f"  Model saved               : {os.path.abspath(args.output)}")
    print("═" * 55)


if __name__ == '__main__':
    main()
