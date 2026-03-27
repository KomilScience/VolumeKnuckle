# ============================================================
# VolumeKnuckle — Control system volume with your fist height
# ============================================================

import cv2                    # OpenCV: webcam + drawing on screen
import mediapipe as mp        # Google's hand tracking AI
import numpy as np            # Math helpers (for mapping values)
import platform               # Detect if we're on Windows/Mac/Linux
import subprocess             # Run system commands (Mac/Linux volume)

# ── Detect which OS we're on ──────────────────────────────────
OS = platform.system()        # Returns "Windows", "Darwin" (Mac), or "Linux"

# =============================================================
# VOLUME CONTROL FUNCTIONS
# =============================================================

def set_volume_mac(level_0_to_100):
    """Set Mac system volume using osascript (built-in Mac command)"""
    level = max(0, min(100, int(level_0_to_100)))
    subprocess.call(["osascript", "-e", f"set volume output volume {level}"])

def set_volume_linux(level_0_to_100):
    """Set Linux system volume using pactl"""
    level = max(0, min(100, int(level_0_to_100)))
    subprocess.call(["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{level}%"])

def set_volume(level_0_to_100):
    """Universal function — calls the right OS-specific volume setter"""
    if OS == "Darwin":
        set_volume_mac(level_0_to_100)
    elif OS == "Linux":
        set_volume_linux(level_0_to_100)
    else:
        print(f"[Volume] {int(level_0_to_100)}%")  # Windows fallback: just print

# =============================================================
# FIST DETECTION
# =============================================================

def is_fist(hand_landmarks):
    """
    Returns True if the hand looks like a closed fist.
    Checks if all 4 fingertips are below their middle knuckles.
    In image coordinates: higher y value = lower on screen = finger curled.
    
    Tip landmarks:   8 (index), 12 (middle), 16 (ring), 20 (pinky)
    Joint landmarks: 6 (index), 10 (middle), 14 (ring), 18 (pinky)
    """
    tip_ids   = [8, 12, 16, 20]
    joint_ids = [6, 10, 14, 18]

    fingers_closed = 0
    for tip, joint in zip(tip_ids, joint_ids):
        tip_y   = hand_landmarks[tip].y
        joint_y = hand_landmarks[joint].y
        if tip_y > joint_y:   # Tip is lower than knuckle = curled
            fingers_closed += 1

    return fingers_closed >= 3

# =============================================================
# MAIN PROGRAM
# =============================================================

def main():
    # ── Set up MediaPipe Hands (new API style) ────────────────
    BaseOptions       = mp.tasks.BaseOptions
    HandLandmarker    = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    # Download the model if not present
    import urllib.request, os
    model_path = "hand_landmarker.task"
    if not os.path.exists(model_path):
        print("Downloading hand landmarker model (~8MB)...")
        url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
        urllib.request.urlretrieve(url, model_path)
        print("Model downloaded!")

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=VisionRunningMode.IMAGE,   # Process one frame at a time
        num_hands=1,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )

    # ── Open webcam ───────────────────────────────────────────
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Could not open webcam.")
        return

    # ── Starting volume ───────────────────────────────────────
    current_volume = 50
    set_volume(current_volume)

    print("✅ VolumeKnuckle running! Raise/lower your FIST to control volume. Press Q to quit.")

    # ── Main loop ─────────────────────────────────────────────
    with HandLandmarker.create_from_options(options) as landmarker:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ Failed to read from webcam.")
                break

            # Mirror the frame so it feels natural
            frame = cv2.flip(frame, 1)
            frame_height, frame_width, _ = frame.shape

            # Convert frame to MediaPipe Image format (expects RGB)
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image  = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

            # Run hand detection on this frame
            result = landmarker.detect(mp_image)

            fist_detected = False

            if result.hand_landmarks:
                # Get the first detected hand's landmarks (list of 21 points)
                hand_landmarks = result.hand_landmarks[0]

                # Draw hand skeleton manually using connections
                h, w = frame_height, frame_width
                # Draw dots on each landmark
                for lm in hand_landmarks:
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    cv2.circle(frame, (cx, cy), 4, (0, 200, 255), -1)

                # Draw connections between landmarks
                connections = mp.tasks.vision.HandLandmarksConnections.HAND_CONNECTIONS
                for conn in connections:
                    start = hand_landmarks[conn.start]
                    end   = hand_landmarks[conn.end]
                    sx, sy = int(start.x * w), int(start.y * h)
                    ex, ey = int(end.x * w),   int(end.y * h)
                    cv2.line(frame, (sx, sy), (ex, ey), (255, 200, 0), 2)

                # Check if it's a fist
                if is_fist(hand_landmarks):
                    fist_detected = True

                    # Get wrist Y position (landmark 0)
                    wrist_y = hand_landmarks[0].y   # 0.0 = top, 1.0 = bottom

                    # Map wrist height to volume
                    # Top of screen (y=0.1) = 100% volume
                    # Bottom of screen (y=0.9) = 0% volume
                    new_volume = np.interp(wrist_y, [0.1, 0.9], [100, 0])
                    new_volume = int(new_volume)

                    if new_volume != current_volume:
                        current_volume = new_volume
                        set_volume(current_volume)

                    # Draw green circle on wrist
                    wx = int(hand_landmarks[0].x * w)
                    wy = int(hand_landmarks[0].y * h)
                    cv2.circle(frame, (wx, wy), 20, (0, 255, 0), -1)
                    cv2.putText(frame, "FIST DETECTED", (10, 80),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)

            # No fist message
            if not fist_detected:
                cv2.putText(frame, "Show closed fist to control volume",
                            (10, 80), cv2.FONT_HERSHEY_SIMPLEX,
                            0.7, (0, 165, 255), 2)

            # ── Volume bar (right side) ───────────────────────
            bar_x      = frame_width - 60
            bar_top    = 50
            bar_bottom = frame_height - 50
            bar_height = bar_bottom - bar_top

            # Background bar
            cv2.rectangle(frame, (bar_x, bar_top), (bar_x + 30, bar_bottom),
                          (100, 100, 100), 2)

            # Filled portion
            fill_height = int(np.interp(current_volume, [0, 100], [0, bar_height]))
            fill_top    = bar_bottom - fill_height
            bar_color   = (0, 255, 0) if current_volume > 66 else \
                          (0, 200, 255) if current_volume > 33 else (0, 0, 255)
            cv2.rectangle(frame, (bar_x, fill_top), (bar_x + 30, bar_bottom),
                          bar_color, -1)

            # Volume % label
            cv2.putText(frame, f"{current_volume}%",
                        (bar_x - 5, bar_top - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            # Title
            cv2.putText(frame, "VolumeKnuckle", (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)

            # Show frame
            cv2.imshow("VolumeKnuckle", frame)

            # Quit on Q
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("👋 Quitting.")
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()