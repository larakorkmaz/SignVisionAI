import cv2
import mediapipe as mp
import math

camera = cv2.VideoCapture(0)
hand_detector = mp.solutions.hands.Hands(
    max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.5
)
drawing_utils = mp.solutions.drawing_utils

score = 0
button_pressed = False

while True:
    ret, frame = camera.read()

    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hand_detector.process(rgb_frame)
    
    button_left = 50
    button_top = 50
    button_right = 250
    button_bottom = 150
    
    button_color = (255, 0, 0)  

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            index_tip = hand_landmarks.landmark[8]
            
            thumb_tip = hand_landmarks.landmark[4]

            frame_height, frame_width, _ = frame.shape

            x_pixel = int(index_tip.x * frame_width)
            y_pixel = int(index_tip.y * frame_height)
            
            thumb_x = int(thumb_tip.x * frame_width)
            thumb_y = int(thumb_tip.y * frame_height)

            distance = math.hypot(
                index_tip.x - thumb_tip.x,
                index_tip.y - thumb_tip.y
            )
            
            pinching = distance < 0.05
            
            
            if ( button_left < x_pixel < button_right and button_top < y_pixel < button_bottom and pinching):
                button_color = (0, 255, 0)
                
                if not button_pressed:
                    score += 1
                    button_pressed = True
                
                cv2.putText(
                    frame,
                    "TOUCHED",
                    (button_left + 20, button_bottom + 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                ) 
                
            else:
                button_pressed = False              

            cv2.circle(frame, (x_pixel, y_pixel), 10, (0, 255, 0), -1)

            cv2.putText(
                frame,
                f"X: {x_pixel} Y: {y_pixel}",
                (x_pixel + 15, y_pixel - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2,
            )
            
            cv2.putText(
                frame,
                f"Distance: {distance:.2f}",
                (30, 260),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255, 255, 0),
                2
            )
            
            cv2.putText(
                frame,
                "PINCHING" if pinching else "NOT PINCHING",
                (30, 300),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (0,255,255),
                2
            )

            drawing_utils.draw_landmarks(
                frame, hand_landmarks, mp.solutions.hands.HAND_CONNECTIONS
            )
            
        cv2.rectangle(frame, (button_left, button_top), (button_right, button_bottom), button_color, -1)
        
        cv2.putText(
            frame,
            "BUTTON",
            (button_left + 45, button_top + 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (255, 255, 255),
            2
        )
        
        cv2.putText(
            frame,
            f"Score: {score}",
            (button_left, button_bottom + 90),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (255, 255, 255),
            2
        )
        

    cv2.imshow("Camera", frame)

    if cv2.waitKey(1) == ord("q"):
        break

camera.release()
cv2.destroyAllWindows()
