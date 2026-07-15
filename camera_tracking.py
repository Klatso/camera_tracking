import cv2
import mediapipe as mp


face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

smile_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_smile.xml')

cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        print("Kamera konnte nicht gelesen werden")
        break
    gray =cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(30, 30))

    for(x, y, w, h) in faces:
        """
        face_roi = frame[y:y+h, x:x+w]
        face_roi = cv2.GaussianBlur(face_roi, (99, 99), 30)
        frame[y:y+h, x:x+w] = face_roi
        """
        cv2.rectangle(frame, (x, y),(x+w, y+ h), (255, 0, 255), 2)
        cv2.putText(frame,"Face recognized!", (x, y -10), cv2.FONT_HERSHEY_SIMPLEX,1,(255,0,255),2)

        roi_gray = gray[y:y+h, x:x+w]
        roi_color = frame[y:y+h, x:x+w]

        smiles = smile_cascade.detectMultiScale(roi_gray, scaleFactor=1.5,minNeighbors=12)

        for(sx, sy, sw, sh) in smiles:
            cv2.rectangle(roi_color,(sx, sy), (sx + sw, sy + sh), (175,255,0), 2)
            cv2.putText(frame,"Smile!", (x, y+h+30), cv2.FONT_HERSHEY_SIMPLEX,1,(175,255,0),2)

        break

    cv2.imshow('Face Tracking', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()