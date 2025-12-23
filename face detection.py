import cv2

# ADD THIS (load face detector)
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

video_capture = cv2.VideoCapture(0)

while True:
    _, img = video_capture.read()

    # ADD THIS (convert to gray)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    # ADD THIS (detect faces)
    faces = face_cascade.detectMultiScale(gray, 1.3, 5)

    # ADD THIS (draw boxes)
    for x, y, w, h in faces:
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 255, 0), 2)

    cv2.imshow("face detection", img)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

video_capture.release()
cv2.destroyAllWindows()
