import numpy as np
import cv2 as cv
from torchvision import transforms
import torch
import json
from model import FERCNN
with open("models/best_model_config.json", "r") as f:
    config = json.load(f)

model = FERCNN(
    num_classes=len(config["classes"]),
    dropout=config["dropout"],
    batchnorm=config["batchnorm"]
)    
model.load_state_dict(torch.load("models/best_model.pt", map_location="cpu", weights_only=True))
model.eval()

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])
face_cascade = cv.CascadeClassifier()

if not face_cascade.load(cv.samples.findFile("models/haarcascade_frontalface_alt.xml")):
    print('--(!)Error loading face cascade')
    exit(0)

cap = cv.VideoCapture(0, cv.CAP_DSHOW)
if not cap.isOpened():
    print("Cannot open camera")
    exit()
while True:
    # Capture frame-by-frame
    ret, frame = cap.read()

    # if frame is read correctly ret is True
    if not ret:
        print("Can't receive frame (stream end?). Exiting ...")
        break
    # Our operations on the frame come here
    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray)

    for (x,y,w,h) in faces:
        center = (x + w//2, y + h//2)
        frame = cv.ellipse(frame, center, (w//2, h//2), 0, 0, 360, (255, 0, 255), 4)
        faceROI = gray[y:y+h,x:x+w]
        resized_face = cv.resize(faceROI,(48, 48), interpolation = cv.INTER_LINEAR)
        face_tensor = transform(resized_face)
        face_tensor = face_tensor.unsqueeze(0)
       
        with torch.no_grad():
            outputs = model(face_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, dim=1)
            label = config["classes"][predicted.item()]
            confidence_percentage = confidence.item() * 100

        cv.putText(frame, f"{label}: {confidence_percentage:.1f}%",
        (x, max(20, y - 10)), cv.FONT_HERSHEY_SIMPLEX,
        0.7, (0, 255, 0), 2)
        
        cv.imshow('Cropped Face', resized_face)
    # Display the resulting frame
    cv.imshow('frame', frame)
    if cv.waitKey(1) == ord('q'):
        break

# When everything done, release the capture
cap.release()
cv.destroyAllWindows()