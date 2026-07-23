# ============================================================
# ALL IMPORTS AT THE TOP
# ============================================================
import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.layers import (Dense, Dropout, GlobalAveragePooling2D,
                                     BatchNormalization)
from tensorflow.keras.applications import EfficientNetB3
from sklearn.metrics import confusion_matrix, classification_report

# ============================================================
# PATHS
# ============================================================
TRAIN_PATH = r"C:\Users\aishi\Downloads\archive\Training"
TEST_PATH  = r"C:\Users\aishi\Downloads\archive\Testing"
OUTPUT_DIR = r"C:\Users\aishi\OneDrive\Desktop\brain tumour"
# ============================================================
# STEP 1 — VERIFY DATASET
# ============================================================
print("Training Dataset Structure")

total = 0

for cls in sorted(os.listdir(TRAIN_PATH)):
    cls_path = os.path.join(TRAIN_PATH, cls)

    if os.path.isdir(cls_path):
        count = len(os.listdir(cls_path))
        total += count
        print(f"{cls}: {count} images")

print(f"Total Training Images: {total}")

# ============================================================
# STEP 2 — LOAD DATASET
# ============================================================
IMG_SIZE = (300, 300)
BATCH_SIZE = 16   # reduced from 32 because 512x512 images are larger

train_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_PATH,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='categorical',
    shuffle=True,
    seed=42
)

val_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_PATH,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode='categorical',
    shuffle=False
)

# Save class names BEFORE .map() overwrites train_ds
CLASS_NAMES = train_ds.class_names
NUM_CLASSES = len(CLASS_NAMES)

print("Class names:", CLASS_NAMES)
print("Number of classes:", NUM_CLASSES)

# ============================================================
# STEP 3 — AUGMENTATION & PREPROCESSING
# ============================================================
layers = tf.keras.layers

augmentation = tf.keras.Sequential([
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.15),
    layers.RandomZoom(0.15),
    layers.RandomContrast(0.1),
    layers.RandomTranslation(0.10, 0.10),
])

def preprocess_train(images, labels):
    images = augmentation(images, training=True)
    images = tf.keras.applications.efficientnet.preprocess_input(images)
    return images, labels

def preprocess_val(images, labels):
    images = tf.keras.applications.efficientnet.preprocess_input(images)
    return images, labels

AUTOTUNE = tf.data.AUTOTUNE
train_ds = train_ds.map(preprocess_train).prefetch(tf.data.AUTOTUNE)
val_ds = val_ds.map(preprocess_val).prefetch(tf.data.AUTOTUNE)
# ============================================================
# STEP 4 — BUILD MODEL
# ============================================================
base_model = tf.keras.applications.EfficientNetB3(
    include_top=False,
    weights='imagenet',
    input_shape=(300, 300, 3)
)
base_model.trainable = False
inputs = tf.keras.Input(shape=(300, 300, 3))
x       = base_model(inputs, training=False)
x = GlobalAveragePooling2D()(x)

x = BatchNormalization()(x)
x = Dropout(0.5)(x)

x = Dense(512, activation='relu')(x)
x = BatchNormalization()(x)
x = Dropout(0.4)(x)

x = Dense(256, activation='relu')(x)
x = BatchNormalization()(x)
x = Dropout(0.3)(x)
outputs = Dense(NUM_CLASSES, activation='softmax')(x)

model = Model(inputs, outputs)
model.summary()

# ============================================================
# STEP 5 — COMPILE
# ============================================================
model.compile(
    optimizer=tf.keras.optimizers.AdamW(
    learning_rate=3e-4,
    weight_decay=1e-5
),
    loss='categorical_crossentropy',
    metrics=[
        'accuracy',
        tf.keras.metrics.Precision(name='precision'),
        tf.keras.metrics.Recall(name='recall'),
        tf.keras.metrics.AUC(name='auc')
    ]
)

# ============================================================
# STEP 6 — CALLBACKS
# ============================================================
callbacks = [
    tf.keras.callbacks.ModelCheckpoint(
        os.path.join(OUTPUT_DIR, 'best_model.keras'),
        monitor='val_accuracy',
        save_best_only=True,
        verbose=1
    ),
    tf.keras.callbacks.EarlyStopping(
    monitor='val_accuracy',
    patience=15,
    restore_best_weights=True,
    verbose=1
),
    tf.keras.callbacks.ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.3,
        patience=5,
        min_lr=1e-7,
        verbose=1
    )
]

# ============================================================
# STEP 7 — TRAIN PHASE 1 (head only, base frozen)
# ============================================================
print("\nPhase 1: T" \
"raining classification head only...")
history1 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=30,
    callbacks=callbacks
)

# ============================================================
# STEP 8 — TRAIN PHASE 2 (unfreeze top layers only)
# ============================================================
print("\nPhase 2: Fine-tuning top layers of EfficientNetB0...")

base_model.trainable = True
for layer in base_model.layers[:-60]:
    layer.trainable = False

# Keep BatchNorm frozen — critical for stable fine-tuning
for layer in base_model.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

print(f"Trainable base layers: {sum(1 for l in base_model.layers if l.trainable)}")

model.compile(
    optimizer=tf.keras.optimizers.AdamW(
    learning_rate=1e-5,
    weight_decay=1e-6
),
    loss='categorical_crossentropy',
    metrics=[
        'accuracy',
        tf.keras.metrics.Precision(name='precision'),
        tf.keras.metrics.Recall(name='recall'),
        tf.keras.metrics.AUC(name='auc')
    ]
)

history2 = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=50,
    callbacks=callbacks
)

# ============================================================
# STEP 9 — PLOT TRAINING HISTORY
# ============================================================
acc          = history1.history['accuracy']     + history2.history['accuracy']
val_acc      = history1.history['val_accuracy'] + history2.history['val_accuracy']
loss         = history1.history['loss']         + history2.history['loss']
val_loss     = history1.history['val_loss']     + history2.history['val_loss']
phase2_start = len(history1.history['accuracy'])
epochs_range = range(len(acc))

plt.figure(figsize=(14, 5))

plt.subplot(1, 2, 1)
plt.plot(epochs_range, acc, label='Train Accuracy')
plt.plot(epochs_range, val_acc, label='Val Accuracy')
plt.axvline(x=phase2_start, color='gray', linestyle='--', label='Fine-tune start')
plt.title('Accuracy — EfficientNetB0')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(epochs_range, loss, label='Train Loss')
plt.plot(epochs_range, val_loss, label='Val Loss')
plt.axvline(x=phase2_start, color='gray', linestyle='--', label='Fine-tune start')
plt.title('Loss — EfficientNetB0')
plt.legend()

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'training_history.png'))
plt.savefig(os.path.join(OUTPUT_DIR, 'training_history.png'))
plt.close()
print("Training history saved!")

# ============================================================
# STEP 10 — CONFUSION MATRIX & CLASSIFICATION REPORT
# ============================================================
y_true = []
y_pred = []

for images, labels in val_ds:
    preds = model.predict(images, verbose=0)
    y_true.extend(np.argmax(labels.numpy(), axis=1))
    y_pred.extend(np.argmax(preds, axis=1))

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES)
plt.title('Confusion Matrix — EfficientNetB0')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'confusion_matrix.png'))
plt.savefig(os.path.join(OUTPUT_DIR, 'confusion_matrix.png'))
plt.close()
print("Confusion matrix saved!")

print("\nClassification Report:")
print(classification_report(y_true, y_pred, target_names=CLASS_NAMES))

# ============================================================
# STEP 11 — SAVE FINAL MODEL
# ============================================================
model.save(os.path.join(OUTPUT_DIR, 'brain_tumor_final_model.keras'))
print("Model saved!")