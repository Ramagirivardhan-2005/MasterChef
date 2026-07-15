import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.optimizers import Adam
import numpy as np
import os

# Optional visualization / metrics
try:
    from sklearn.metrics import confusion_matrix, classification_report
    import matplotlib.pyplot as plt
    import seaborn as sns
    _HAS_VIZ = True
except Exception:
    _HAS_VIZ = False

# =========================
# CONFIGURATION
# =========================
input_shape = (64, 64, 3)
batch_size = 32
epochs = 8
learning_rate = 0.001

# =========================
# DATASET PATHS
# =========================
train_dir = r"Vegetable Images/train"
val_dir = r"Vegetable Images/validation"
test_dir = r"Vegetable Images/test"

# =========================
# DATA GENERATORS
# =========================
train_datagen = ImageDataGenerator(rescale=1./255)
val_datagen = ImageDataGenerator(rescale=1./255)
test_datagen = ImageDataGenerator(rescale=1./255)

train_data = train_datagen.flow_from_directory(train_dir, target_size=input_shape[:2], batch_size=batch_size, class_mode='categorical')
val_data = val_datagen.flow_from_directory(val_dir, target_size=input_shape[:2], batch_size=batch_size, class_mode='categorical')
test_data = test_datagen.flow_from_directory(test_dir, target_size=input_shape[:2], batch_size=batch_size, class_mode='categorical')

# =========================
# DATASET INFORMATION
# =========================
num_classes = train_data.num_classes

print("DATASET INFORMATION:")
print(f"Number of Classes: {num_classes}")
print(f"Training Samples: {train_data.samples}")
print(f"Validation Samples: {val_data.samples}")
print(f"Test Samples: {test_data.samples}")
print(f"Batch Size: {batch_size}")
print(f"Input Shape: {input_shape}")

# =========================
# MODEL ARCHITECTURE - 7 LAYERS, 2 MAXPOOL
# =========================
model = models.Sequential([
    layers.Input(shape=input_shape, name='input_layer'),

    layers.Conv2D(32, (3, 3), activation='relu', padding='same', name='conv1'),
    layers.MaxPooling2D(2, 2, name='pool1'),

    layers.Conv2D(64, (3, 3), activation='relu', padding='same', name='conv2'),
    layers.MaxPooling2D(2, 2, name='pool2'),

    layers.Flatten(name='flatten'),
    layers.Dense(128, activation='relu', name='dense1'),
    layers.Dense(num_classes, activation='softmax', name='output')
])

# =========================
# OPTIMIZER AND COMPILATION
# =========================
optimizer = Adam(learning_rate=learning_rate)
model.compile(optimizer=optimizer, loss='categorical_crossentropy', metrics=['accuracy'])

# =========================
# LAYER INFORMATION
# =========================
print("\nLAYER INFORMATION:")
print("=" * 90)
print(f"{'Layer':<15} {'Type':<15} {'Input Shape':<20} {'Output Shape':<20} {'Parameters':<12}")
print("-" * 90)

current_shape = input_shape
total_params = 0

for layer in model.layers:
    layer_type = layer.__class__.__name__
    params = layer.count_params()
    total_params += params
    input_shape_str = str(current_shape)

    # Determine output shape
    if 'Conv2D' in layer_type:
        filters = layer.filters
        output_shape = (current_shape[0], current_shape[1], filters)
    elif 'MaxPooling2D' in layer_type:
        output_shape = (current_shape[0]//2, current_shape[1]//2, current_shape[2])
    elif 'Flatten' in layer_type:
        output_shape = (np.prod(current_shape),)
    elif 'Dense' in layer_type:
        output_shape = (layer.units,)
    else:
        output_shape = current_shape

    print(f"{layer.name:<15} {layer_type:<15} {input_shape_str:<20} {str(output_shape):<20} {params}")
    current_shape = output_shape

print("-" * 90)
print(f"Total Parameters: {total_params:,}")
print("=" * 90)

# =========================
# ACTIVATION FUNCTIONS
# =========================
activation_count = {}
for layer in model.layers:
    if hasattr(layer, 'activation'):
        name = layer.activation.__name__
        activation_count[name] = activation_count.get(name, 0) + 1

print("\nACTIVATION FUNCTIONS:")
for act, count in activation_count.items():
    print(f"{act}: {count} layers")

# =========================
# TRAINING WITH EPOCH-WISE METRICS + STORE HISTORY
# =========================
print(f"\nTRAINING STARTED:")
print("=" * 80)
print(f"{'Epoch':<6} {'Train Acc':<10} {'Train Loss':<10} {'Val Acc':<10} {'Val Loss':<10} {'Train Err':<10} {'Val Err':<10}")
print("-" * 80)

train_acc_history = []
val_acc_history = []

for epoch in range(epochs):
    history = model.fit(train_data, epochs=1, validation_data=val_data, verbose=0)

    train_acc = history.history['accuracy'][0] * 100
    val_acc = history.history['val_accuracy'][0] * 100

    train_loss = history.history['loss'][0]
    val_loss = history.history['val_loss'][0]

    train_err = 100 - train_acc
    val_err = 100 - val_acc

    train_acc_history.append(train_acc)
    val_acc_history.append(val_acc)

    print(f"{epoch+1:<6} {train_acc:<10.2f} {train_loss:<10.4f} {val_acc:<10.2f} {val_loss:<10.4f} {train_err:<10.2f} {val_err:<10.2f}")

print("-" * 80)

# =========================
# TRAINING vs VALIDATION ACCURACY GRAPH
# =========================
if _HAS_VIZ:
    plt.figure(figsize=(10, 6))
    plt.plot(train_acc_history, label='Training Accuracy')
    plt.plot(val_acc_history, label='Validation Accuracy')
    plt.title("Training vs Validation Accuracy per Epoch")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.legend()
    plt.grid()
    plt.savefig("accuracy_plot.png", dpi=150)
    plt.close()
    print("Saved accuracy plot as accuracy_plot.png")

# =========================
# FINAL EVALUATION
# =========================
print("\nFINAL EVALUATION:")
train_loss, train_accuracy = model.evaluate(train_data, verbose=0)
val_loss, val_accuracy = model.evaluate(val_data, verbose=0)
test_loss, test_accuracy = model.evaluate(test_data, verbose=0)

train_accuracy_pct = train_accuracy * 100
val_accuracy_pct = val_accuracy * 100
test_accuracy_pct = test_accuracy * 100

print(f"Training Accuracy: {train_accuracy_pct:.2f}%")
print(f"Validation Accuracy: {val_accuracy_pct:.2f}%")
print(f"Test Accuracy: {test_accuracy_pct:.2f}%")

model.save("vegetable_classifier_7layer.h5")
print("\nModel saved as 'vegetable_classifier_7layer.h5'")

# =========================
# CONFUSION MATRIX + REPORT
# =========================
print("\nComputing predictions for confusion matrix...")

y_pred_probs = model.predict(test_data, verbose=0)
y_pred = np.argmax(y_pred_probs, axis=1)
y_true = test_data.classes

labels = [None] * len(train_data.class_indices)
for name, idx in train_data.class_indices.items():
    labels[idx] = name

cm = confusion_matrix(y_true, y_pred)
print("\nConfusion Matrix:")
print(cm)

# CONFUSION MATRIX GRAPH
if _HAS_VIZ:
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', xticklabels=labels, yticklabels=labels, cmap='Blues')
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig("confusion_matrix_graph.png", dpi=150)
    plt.close()
    print("Saved confusion matrix graph as confusion_matrix_graph.png")

# CLASSIFICATION REPORT
report = classification_report(y_true, y_pred, target_names=labels, zero_division=0)
print("\nClassification Report:\n", report)
with open("classification_report.txt", "w", encoding="utf-8") as f:
    f.write(report)
print("Saved classification_report.txt")
