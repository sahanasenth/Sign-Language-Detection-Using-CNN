import cv2
import numpy as np
from textblob import TextBlob
from tensorflow.keras.models import load_model

# Load trained model (change path if needed)
model = load_model("model/sign_model.h5")

# Folder containing categories
CATEGORIES = ['Hi', 'I don\'t know', 'What is your name', 'Who are you', 'What is this',
              'Where are you', 'How are you', 'I am hungry', 'I am ironman', 'I love you',
              'I hate you', 'I am sick', 'I am sleeping', 'I am thirsty', 'I am in home',
              'Thank you']

IMG_SIZE = 50
box_size = 300

# Open webcam
cap = cv2.VideoCapture(0)
cv2.namedWindow("Hand Image")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert to grayscale
    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Extract hand region inside the box
    hand_box = gray_frame[0:box_size, 0:box_size]

    # Resize for prediction
    resized_frame = cv2.resize(hand_box, (IMG_SIZE, IMG_SIZE))
    prepared_image = np.array(resized_frame).reshape(-1, IMG_SIZE, IMG_SIZE, 1) / 255.0

    # Prediction
    prediction = model.predict(prepared_image)
    predicted_class = np.argmax(prediction)
    predicted_category = CATEGORIES[predicted_class]

    # Convert text to cleaned output
    output_message = TextBlob(predicted_category)
    print(output_message)

    # Display predicted text
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, predicted_category, (10, 30), font, 1, (255, 255, 255), 2, cv2.LINE_AA)

    # Draw boundary box
    cv2.rectangle(frame, (0, 0), (box_size, box_size), (0, 255, 0), 2)

    # Show windows
    cv2.imshow("Hand Image", resized_frame)
    cv2.imshow("Hand Sign Recognition", frame)

    # Exit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# Release
cap.release()
cv2.destroyAllWindows()
