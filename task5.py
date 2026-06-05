import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import Flatten, Dense


calories = {
    "Pizza": 285,
    "Burger": 295,
    "Apple": 95,
    "Banana": 105,
    "Sandwich": 250
}

dataset_path = "dataset2"
img_size = 64

datagen = ImageDataGenerator(
    rescale=1./255,
    validation_split=0.2
)

train_data = datagen.flow_from_directory(
    dataset_path,
    target_size=(img_size, img_size),
    batch_size=32,
    class_mode='categorical',
    subset='training'
)

val_data = datagen.flow_from_directory(
    dataset_path,
    target_size=(img_size, img_size),
    batch_size=32,
    class_mode='categorical',
    subset='validation'
)

class_names = list(train_data.class_indices.keys())

model = Sequential([
    Conv2D(32,(3,3),activation='relu',
           input_shape=(img_size,img_size,3)),
    MaxPooling2D(),

    Conv2D(64,(3,3),activation='relu'),
    MaxPooling2D(),

    Flatten(),

    Dense(128,activation='relu'),
    Dense(len(class_names),activation='softmax')
])

model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("Training Model...")
model.fit(
    train_data,
    validation_data=val_data,
    epochs=5
)

print("Training Complete")

image_path = input("Enter image path: ")

img = cv2.imread(image_path)

if img is None:
    print("Image not found")
    exit()

display = img.copy()

img = cv2.resize(img, (img_size, img_size))
img = img.astype("float32") / 255.0
img = np.expand_dims(img, axis=0)

prediction = model.predict(img, verbose=0)

class_id = np.argmax(prediction)
food_name = class_names[class_id]

estimated_calories = calories.get(food_name, "Unknown")

print("Food :", food_name)
print("Estimated Calories :", estimated_calories)

cv2.putText(
    display,
    f"{food_name} - {estimated_calories} kcal",
    (20,40),
    cv2.FONT_HERSHEY_SIMPLEX,
    1,
    (0,255,0),
    2
)

cv2.imshow("Prediction", display)
cv2.waitKey(0)
cv2.destroyAllWindows()