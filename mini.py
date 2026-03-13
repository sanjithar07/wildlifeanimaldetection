import cv2
import numpy as np

# Load model files
prototxt = "MobileNetSSD_deploy.prototxt"
model = "MobileNetSSD_deploy.caffemodel"

net = cv2.dnn.readNetFromCaffe(prototxt, model)

# Object classes
CLASSES = ["background","aeroplane","bicycle","bird","boat","bottle","bus",
           "car","cat","chair","cow","diningtable","dog","horse","motorbike",
           "person","pottedplant","sheep","sofa","train","tvmonitor"]

# Animals we want to detect
animals = ["bird","cat","cow","dog","horse","sheep"]

# IP Webcam URL
url = "http://100.65.57.160:8080/video"
cap = cv2.VideoCapture(url)

while True:
    ret, frame = cap.read()

    if not ret:
        break

    h, w = frame.shape[:2]

    blob = cv2.dnn.blobFromImage(frame, 0.007843, (300,300), 127.5)

    net.setInput(blob)
    detections = net.forward()

    for i in range(detections.shape[2]):

        confidence = detections[0,0,i,2]

        if confidence > 0.6:

            idx = int(detections[0,0,i,1])
            label = CLASSES[idx]

            # Check if detected object is animal
            if label in animals:

                print("Animal detected:", label)

                box = detections[0,0,i,3:7] * np.array([w,h,w,h])
                (startX,startY,endX,endY) = box.astype("int")

                cv2.rectangle(frame,(startX,startY),(endX,endY),(0,255,0),2)

                text = "Animal: " + label
                cv2.putText(frame,text,(startX,startY-10),
                            cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,0),2)

    cv2.imshow("Wildlife Detection", frame)

    if cv2.waitKey(1) == 27:
        break

cap.release()

cv2.destroyAllWindows()