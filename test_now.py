import tensorflow as tf
import cv2
import numpy as np

model = tf.keras.models.load_model("models/best_model.h5")

emotion_labels = ['Angry','Disgust','Fear','Happy','Sad','Surprise','Neutral']

img = cv2.imread("sample.jpg")
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img = cv2.resize(img, (96, 96))
img = img.astype("float32") / 255.0
img = img.reshape(1, 96, 96, 3)

pred = model.predict(img)[0]
emotion = emotion_labels[np.argmax(pred)]

print("Prediction:", emotion, "Confidence:", pred[np.argmax(pred)])
