import os
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

# ===============================
# DATASET PATH
# ===============================
data_dir = r"C:\Users\HP\AI ML Project\Dataset\bloodcells_dataset"

# ===============================
# LOAD IMAGE PATHS INTO DATAFRAME
# ===============================
filepaths = []
labels = []

for class_name in os.listdir(data_dir):
    class_dir = os.path.join(data_dir, class_name)

    if not os.path.isdir(class_dir):
        continue

    for file in os.listdir(class_dir):
        if file.lower().endswith(('.jpg', '.jpeg', '.png')):
            filepaths.append(os.path.join(class_dir, file))
            labels.append(class_name)

bloodCell_df = pd.DataFrame({
    "filepaths": filepaths,
    "labels": labels
})

print("Total Images:", len(bloodCell_df))
print(bloodCell_df['labels'].value_counts())

# ===============================
# TRAIN / VALIDATION / TEST SPLIT
# ===============================
train_df, test_df = train_test_split(
    bloodCell_df,
    test_size=0.3,
    random_state=42,
    stratify=bloodCell_df['labels']
)

train_df, val_df = train_test_split(
    train_df,
    test_size=0.2,
    random_state=42,
    stratify=train_df['labels']
)

print("Train:", train_df.shape)
print("Validation:", val_df.shape)
print("Test:", test_df.shape)

# ===============================
# IMAGE GENERATORS
# ===============================
image_gen = ImageDataGenerator(
    preprocessing_function=preprocess_input
)

train = image_gen.flow_from_dataframe(
    dataframe=train_df,
    x_col="filepaths",
    y_col="labels",
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    shuffle=True
)

val = image_gen.flow_from_dataframe(
    dataframe=val_df,
    x_col="filepaths",
    y_col="labels",
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    shuffle=False
)

test = image_gen.flow_from_dataframe(
    dataframe=test_df,
    x_col="filepaths",
    y_col="labels",
    target_size=(224, 224),
    batch_size=32,
    class_mode='categorical',
    shuffle=False
)

num_classes = len(train.class_indices)

# ===============================
# CNN MODEL
# ===============================
model = keras.models.Sequential([
    keras.layers.Conv2D(32, (3,3), activation='relu', input_shape=(224,224,3)),
    keras.layers.BatchNormalization(),
    keras.layers.MaxPool2D(2,2),

    keras.layers.Conv2D(64, (3,3), activation='relu'),
    keras.layers.BatchNormalization(),
    keras.layers.MaxPool2D(2,2),

    keras.layers.Conv2D(128, (3,3), activation='relu'),
    keras.layers.BatchNormalization(),
    keras.layers.MaxPool2D(2,2),

    keras.layers.Flatten(),
    keras.layers.Dense(256, activation='relu'),
    keras.layers.Dropout(0.5),
    keras.layers.Dense(num_classes, activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

model.summary()

# ===============================
# TRAIN MODEL
# ===============================
history = model.fit(
    train,
    epochs=10,
    validation_data=val,
    verbose=1
)

# ===============================
# PREDICTIONS
# ===============================
pred = model.predict(test)
pred_classes = np.argmax(pred, axis=1)

label_map = dict((v, k) for k, v in train.class_indices.items())
pred_labels = [label_map[k] for k in pred_classes]

y_test = test_df['labels'].values

# ===============================
# EVALUATION
# ===============================
print(classification_report(y_test, pred_labels))
print("Accuracy: {:.2f}%".format(accuracy_score(y_test, pred_labels)*100))

# ===============================
# CONFUSION MATRIX
# ===============================
cm = confusion_matrix(y_test, pred_labels)

plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=train.class_indices.keys(),
            yticklabels=train.class_indices.keys())
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

# ===============================
# PLOT TRAINING RESULTS
# ===============================
plt.plot(history.history['accuracy'])
plt.plot(history.history['val_accuracy'])
plt.title("Model Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend(["Train", "Validation"])
plt.show()

plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.title("Model Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend(["Train", "Validation"])
plt.show()

# ===============================
# SAVE MODEL
# ===============================
model.save("Blood_Cell_Classifier.h5")

print("Model Saved Successfully!")
