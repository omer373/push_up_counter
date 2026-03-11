import cv2
import mediapipe as mp
import numpy as np

mp_pose = mp.solutions.pose
mp_draw = mp.solutions.drawing_utils

# ── Angle helper ──────────────────────────────────────────────────────────────
def calculate_angle(a, b, c):
    a, b, c = np.array(a), np.array(b), np.array(c)
    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - \
              np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(np.degrees(radians))
    if angle > 180:
        angle = 360 - angle
    return angle

# ── View detection using shoulder distance ────────────────────────────────────
def detect_view(lm):
    """
    Uses horizontal distance between shoulders to detect view:
      - Large distance  -> FRONT view
      - Small distance  -> SIDE view
        - Which side: whichever shoulder is closer to center of frame (x ~ 0.5)
    """
    r = lm[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
    l = lm[mp_pose.PoseLandmark.LEFT_SHOULDER.value]

    shoulder_distance = abs(r.x - l.x)

    # If shoulders are far apart horizontally → front view
    # Threshold 0.2 means 20% of frame width apart
    if shoulder_distance > 0.2:
        return "front"

    # Side view: check which shoulder is closer to center (x = 0.5)
    # The visible/forward shoulder will be nearer to the center of the frame
    r_center_dist = abs(r.x - 0.5)
    l_center_dist = abs(l.x - 0.5)

    if r_center_dist < l_center_dist:
        return "side_right"
    else:
        return "side_left"

# ── Compute angle based on current view ───────────────────────────────────────
def compute_angle(lm, view):
    def pt(idx):
        return [lm[idx].x, lm[idx].y]

    PL = mp_pose.PoseLandmark

    if view == "side_right":
        return calculate_angle(
            pt(PL.RIGHT_SHOULDER.value),
            pt(PL.RIGHT_ELBOW.value),
            pt(PL.RIGHT_WRIST.value)
        )
    elif view == "side_left":
        return calculate_angle(
            pt(PL.LEFT_SHOULDER.value),
            pt(PL.LEFT_ELBOW.value),
            pt(PL.LEFT_WRIST.value)
        )
    else:  # front — average both arms
        angle_r = calculate_angle(
            pt(PL.RIGHT_SHOULDER.value),
            pt(PL.RIGHT_ELBOW.value),
            pt(PL.RIGHT_WRIST.value)
        )
        angle_l = calculate_angle(
            pt(PL.LEFT_SHOULDER.value),
            pt(PL.LEFT_ELBOW.value),
            pt(PL.LEFT_WRIST.value)
        )
        return (angle_r + angle_l) / 2.0

# ── Elbow position for angle label ────────────────────────────────────────────
def get_elbow_px(lm, view, h, w):
    PL = mp_pose.PoseLandmark
    if view == "side_right":
        idx = PL.RIGHT_ELBOW.value
    elif view == "side_left":
        idx = PL.LEFT_ELBOW.value
    else:
        idx = PL.RIGHT_ELBOW.value
    return int(lm[idx].x * w), int(lm[idx].y * h)

# ── HUD config ────────────────────────────────────────────────────────────────
VIEW_LABEL = {
    "front":      "Front View",
    "side_right": "Side View (Right)",
    "side_left":  "Side View (Left)",
}
VIEW_COLOR = {
    "front":      (0, 200, 255),
    "side_right": (255, 180, 0),
    "side_left":  (180, 255, 0),
}

# ── Thresholds ────────────────────────────────────────────────────────────────
UP_THRESHOLD   = 150
DOWN_THRESHOLD = 95
BUFFER_SIZE    = 5

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    cap = None
    for index in range(3):
        temp = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if temp.isOpened():
            cap = temp
            print(f"Webcam found at index {index}")
            break
        temp.release()

    if cap is None:
        print("ERROR: No webcam found. Please check your camera connection.")
        return

    counter      = 0
    stage        = None
    angle_buffer = []
    current_view = "unknown"
    prev_view    = "unknown"

    with mp_pose.Pose(min_detection_confidence=0.6,
                      min_tracking_confidence=0.6) as pose:

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                print("Cannot read frame from webcam.")
                break

            # Flip to fix mirrored webcam
            frame = cv2.flip(frame, 1)

            image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image.flags.writeable = False
            results = pose.process(image)
            image.flags.writeable = True
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

            h, w, _ = image.shape
            angle = None

            if results.pose_landmarks:
                lm = results.pose_landmarks.landmark

                # Detect view using shoulder distance
                current_view = detect_view(lm)

                # Reset on view change
                if current_view != prev_view:
                    angle_buffer.clear()
                    stage = None
                    prev_view = current_view

                # Compute and smooth angle
                raw_angle = compute_angle(lm, current_view)
                angle_buffer.append(raw_angle)
                if len(angle_buffer) > BUFFER_SIZE:
                    angle_buffer.pop(0)
                angle = np.mean(angle_buffer)

                # Count logic
                if angle > UP_THRESHOLD:
                    stage = "up"
                if angle < DOWN_THRESHOLD and stage == "up":
                    stage = "down"
                    counter += 1

                # Draw skeleton
                mp_draw.draw_landmarks(
                    image,
                    results.pose_landmarks,
                    mp_pose.POSE_CONNECTIONS,
                    mp_draw.DrawingSpec(color=(0, 255, 0), thickness=2, circle_radius=3),
                    mp_draw.DrawingSpec(color=(255, 255, 255), thickness=2)
                )

                # Angle label near elbow
                ex, ey = get_elbow_px(lm, current_view, h, w)
                cv2.putText(image, f"{int(angle)}",
                            (ex - 40, ey - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

                # Show shoulder distance for tuning (remove later if you want)
                r = lm[mp_pose.PoseLandmark.RIGHT_SHOULDER.value]
                l = lm[mp_pose.PoseLandmark.LEFT_SHOULDER.value]
                dist = abs(r.x - l.x)
                cv2.putText(image, f"Shoulder dist: {dist:.2f}",
                            (10, h - 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (180, 180, 180), 1)

            # ── HUD ───────────────────────────────────────────────────────────

            # Counter box (top-left)
            cv2.rectangle(image, (0, 0), (230, 80), (0, 0, 0), -1)
            cv2.putText(image, "PUSH-UPS",
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
            cv2.putText(image, str(counter),
                        (10, 70), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (0, 255, 0), 3)

            # View indicator (top-right)
            label = VIEW_LABEL.get(current_view, "Detecting...")
            color = VIEW_COLOR.get(current_view, (200, 200, 200))
            label_size, _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2)
            lx = w - label_size[0] - 15
            cv2.rectangle(image, (lx - 8, 5), (w - 5, 35), (0, 0, 0), -1)
            cv2.putText(image, label,
                        (lx, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 2)

            # Stage indicator (bottom-left)
            stage_color = (0, 255, 0) if stage == "up" else (0, 100, 255)
            cv2.putText(image, f"Stage: {stage or '-'}",
                        (10, h - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, stage_color, 2)

            # Angle display (bottom-right)
            if angle is not None:
                cv2.putText(image, f"Angle: {int(angle)}",
                            (w - 180, h - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

            cv2.imshow("Push-Up Counter", image)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nSession complete! Total push-ups: {counter}")

if __name__ == "__main__":
    main()