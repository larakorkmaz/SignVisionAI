import cv2
import mediapipe as mp

camera = cv2.VideoCapture(0)
hand_detector = mp.solutions.hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)
drawing_utils = mp.solutions.drawing_utils

while True:
    ret, frame = camera.read()

    if not ret:
        break
    
    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hand_detector.process(rgb_frame)
    
    if results.multi_hand_landmarks:

        for hand_info in results.multi_handedness:
            print(hand_info.classification[0].label)

        for hand_landmarks in results.multi_hand_landmarks:
            drawing_utils.draw_landmarks(
                frame,
                hand_landmarks,
                mp.solutions.hands.HAND_CONNECTIONS
            )

    cv2.imshow("Camera", frame)

    if cv2.waitKey(1) == ord('q'):
        break

camera.release()
cv2.destroyAllWindows()