# ✊ VolumeKnuckle

Control your system volume using only your fist height — no keyboard, no buttons.

## 🧠 Concept

Inspired by **potentiometers** in electronics: a physical dial maps position → voltage.
VolumeKnuckle maps **fist height → digital volume value** — analog-to-digital conversion in software.

## 🛠 Tech Stack

- **OpenCV** — webcam capture and on-screen drawing
- **MediaPipe Hands** — real-time hand landmark detection
- **pycaw** (Windows) / **osascript** (Mac) / **pactl** (Linux) — system volume control

## 🚀 Setup
```bash
pip install opencv-python mediapipe numpy

# Windows only:
pip install pycaw comtypes
```

## ▶️ Run
```bash
python main.py
```

## 🤜 How to Use

1. Open your hand flat toward the camera so MediaPipe calibrates
2. Close your hand into a **fist**
3. **Raise your fist** → volume increases
4. **Lower your fist** → volume decreases
5. Press **Q** to quit

## 🐛 Common Fixes

| Problem | Fix |
|---|---|
| Volume doesn't change on Mac | System Preferences → Privacy → Accessibility → add Terminal |
| pycaw fails | You're probably on Linux — use `pactl` (already handled) |
| Fist not detected | Show open hand first, then slowly close it |

## 💡 Hardware Concept

A **potentiometer** converts physical rotation into voltage (0V → 5V).
Your fist height does the same: position (0px → 720px) → volume (0 → 100).
Both are **analog-to-digital conversions** — continuous physical input mapped to discrete digital values.
```

---

## 🧩 Step 5 — Key Concepts Explained Simply

**Why do we flip the frame?**
Without flipping, when you move your hand right, it appears to go left on screen — like a backwards mirror. `cv2.flip(frame, 1)` fixes that.

**Why convert BGR → RGB?**
Your webcam gives colors in Blue-Green-Red order (OpenCV's default). MediaPipe expects Red-Green-Blue. One line fixes it.

**How does `np.interp` work?**
It's a translator between two number ranges. Example:
```
Fist at top of screen → wrist_y = 0.0 → volume = 100
Fist at bottom        → wrist_y = 1.0 → volume = 0# VolumeKnuckle
