import cv2
import mediapipe as mp
import numpy as np
from collections import deque


mp_face_mesh = mp.solutions.face_mesh

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: Could not open webcam.")
    exit()

yaw_history = deque(maxlen=5)
pitch_history = deque(maxlen=5)
roll_history = deque(maxlen=5)

center_yaw = None
center_pitch = None


def get_direction(yaw, pitch):
    if yaw < -7:
        return "Looking Left"
    elif yaw > 7:
        return "Looking Right"
    elif pitch < -7:
        return "Looking Down"
    elif pitch > 7:
        return "Looking Up"
    else:
        return "Looking Center"


print("Look straight at the camera when the app starts.")
print("Press 'c' anytime to recalibrate center.")
print("Press 'q' to quit.")

while True:
    success, frame = cap.read()

    if not success:
        print("Error: Could not read frame.")
        break

    frame = cv2.flip(frame, 1)
    height, width, _ = frame.shape

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = face_mesh.process(rgb_frame)

    if results.multi_face_landmarks:
        face_landmarks = results.multi_face_landmarks[0]

        # Important MediaPipe face landmark IDs
        landmark_ids = {
            "nose": 1,
            "chin": 152,
            "left_eye": 33,
            "right_eye": 263,
            "left_mouth": 61,
            "right_mouth": 291
        }

        image_points = []

        for name, idx in landmark_ids.items():
            landmark = face_landmarks.landmark[idx]
            x = int(landmark.x * width)
            y = int(landmark.y * height)

            image_points.append((x, y))
            cv2.circle(frame, (x, y), 4, (0, 255, 0), -1)

        image_points = np.array(image_points, dtype=np.float64)

        # Approximate 3D model points of a human face
        model_points = np.array([
            (0.0, 0.0, 0.0),             # Nose tip
            (0.0, -330.0, -65.0),        # Chin
            (-225.0, 170.0, -135.0),     # Left eye corner
            (225.0, 170.0, -135.0),      # Right eye corner
            (-150.0, -150.0, -125.0),    # Left mouth corner
            (150.0, -150.0, -125.0)      # Right mouth corner
        ], dtype=np.float64)

        focal_length = width
        center = (width / 2, height / 2)

        camera_matrix = np.array([
            [focal_length, 0, center[0]],
            [0, focal_length, center[1]],
            [0, 0, 1]
        ], dtype=np.float64)

        distortion_coeffs = np.zeros((4, 1), dtype=np.float64)

        success, rotation_vector, translation_vector = cv2.solvePnP(
            model_points,
            image_points,
            camera_matrix,
            distortion_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE
        )

        rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
        angles, _, _, _, _, _ = cv2.RQDecomp3x3(rotation_matrix)

        raw_pitch = angles[0] * 360
        raw_yaw = angles[1] * 360
        raw_roll = angles[2] * 360

        # Auto-calibrate center on first face detection
        if center_yaw is None:
            center_yaw = raw_yaw
            center_pitch = raw_pitch

        yaw = raw_yaw - center_yaw
        pitch = raw_pitch - center_pitch
        roll = raw_roll

        yaw_history.append(yaw)
        pitch_history.append(pitch)
        roll_history.append(roll)

        smooth_yaw = sum(yaw_history) / len(yaw_history)
        smooth_pitch = sum(pitch_history) / len(pitch_history)
        smooth_roll = sum(roll_history) / len(roll_history)

        # Landmark-based direction detection
        nose_x, nose_y = image_points[0]
        chin_x, chin_y = image_points[1]
        left_eye_x, left_eye_y = image_points[2]
        right_eye_x, right_eye_y = image_points[3]
        left_mouth_x, left_mouth_y = image_points[4]
        right_mouth_x, right_mouth_y = image_points[5]

        eye_center_x = (left_eye_x + right_eye_x) / 2
        eye_center_y = (left_eye_y + right_eye_y) / 2

        mouth_center_y = (left_mouth_y + right_mouth_y) / 2

        face_width = abs(right_eye_x - left_eye_x)
        face_height = abs(chin_y - eye_center_y)

        horizontal_ratio = (nose_x - eye_center_x) / face_width
        vertical_ratio = (nose_y - eye_center_y) / face_height

        if horizontal_ratio < -0.12:
            direction = "Looking Left"
        elif horizontal_ratio > 0.12:
            direction = "Looking Right"
        elif vertical_ratio < 0.38:
            direction = "Looking Up"
        elif vertical_ratio > 0.55:
            direction = "Looking Down"
        else:
            direction = "Looking Center"

        nose_x, nose_y = image_points[0].astype(int)

        end_x = int(nose_x + smooth_yaw * 12)
        end_y = int(nose_y - smooth_pitch * 12)

        cv2.line(frame, (nose_x, nose_y), (end_x, end_y), (255, 0, 0), 4)

        cv2.rectangle(frame, (20, 20), (390, 185), (0, 0, 0), -1)

        cv2.putText(frame, direction, (30, 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.putText(frame, "Real-time Head Pose", (30, 95),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.putText(frame, "Press 'q' to quit", (30, 125),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.putText(frame, "Press 'c' to recalibrate", (30, 155),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    else:
        cv2.putText(frame, "No face detected", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    cv2.imshow("3D Head Pose Estimation", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord("q"):
        break

    if key == ord("c"):
        center_yaw = None
        center_pitch = None
        yaw_history.clear()
        pitch_history.clear()
        roll_history.clear()
        print("Center recalibrated. Look straight.")

cap.release()
cv2.destroyAllWindows()