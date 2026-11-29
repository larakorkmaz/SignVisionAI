import cv2
import csv
import mediapipe as mp

camera = cv2.VideoCapture(0)

hand_detector = mp.solutions.hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5,
)

label = "H"

while True:
    ret, frame = camera.read()

    if not ret:
        break

    frame = cv2.flip(frame, 1)

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hand_detector.process(rgb_frame)

    if results.multi_hand_landmarks:
        hand_landmarks = results.multi_hand_landmarks[0]

        row = [label]

        for landmark in hand_landmarks.landmark:
            row.extend([landmark.x, landmark.y, landmark.z])

    cv2.imshow("Collect Data", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("s") and results.multi_hand_landmarks:
        with open("dataset/landmarks.csv", "a", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(row)

        print(f"{label} kaydedildi")

    if key == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()