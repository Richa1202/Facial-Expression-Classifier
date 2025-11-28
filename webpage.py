import streamlit as st
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image
import cv2

st.title('Facial Expression Classifier!')
model = load_model('expression_detector_colab.h5')
class_names = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']
class_names = [i.upper() for i in class_names]
uploaded_image = None

choice = st.radio("Choose input method:", ("Upload Image", "Click Image", "Real Time Detection"))


if choice == "Real Time Detection":
    run = st.checkbox("Run Real-time Detection")
    FRAME_WINDOW = st.image([])
    cap = cv2.VideoCapture(0)

    while run:
        ret, frame = cap.read()
        if ret:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            resized = cv2.resize(gray, (48, 48))
            img_array = image.img_to_array(resized) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            prediction = model.predict(img_array)
            predicted_index = np.argmax(prediction)
            predicted_class = class_names[predicted_index]
            confidence = round(prediction[0][predicted_index] * 100, 2)

            cv2.putText(frame, f"{predicted_class} ({confidence}%)",
                        (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

            FRAME_WINDOW.image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()




else:
    if choice == "Upload Image":
        uploaded_image = st.file_uploader("Upload Image", type=["jpg", "png", "jpeg"])

    elif choice == "Click Image":
        uploaded_image = st.camera_input("Click Image here")


    if uploaded_image is not None:
            st.image(uploaded_image, width=230)
            uploaded_image = Image.open(uploaded_image).convert('L')
            
            uploaded_image = uploaded_image.resize((48,48))

            img_array = image.img_to_array(uploaded_image) / 255.0
            img_array = np.expand_dims(img_array, axis=0)

            if st.button('Predict'):
                prediction = model.predict(img_array)
                predicted_index = np.argmax(prediction)
                predicted_class = class_names[predicted_index]
                confidence = round(prediction[0][predicted_index] * 100, 2)
                print(predicted_class)

                st.write(f"Predicted {predicted_class} with confidence {confidence}")
