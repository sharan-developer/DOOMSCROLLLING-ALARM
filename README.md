# AI-Powered Doomscrolling Detection Alarm

A real-time computer vision system that detects when you're continuously looking down at your phone (doomscrolling) and triggers an alarm to help you break the habit.

## 🎯 Project Overview

This project uses your laptop's webcam to monitor your head position. When it detects that you've been looking downward (toward your phone) for more than 20 seconds continuously, it triggers an alarm sound and displays a warning message.

## 🛠️ Tech Stack

- **Python 3.7+**
- **OpenCV** - Webcam access and video processing
- **MediaPipe Face Mesh** - Facial landmark detection
- **NumPy** - Mathematical calculations
- **Pygame** - Alarm sound generation

## 📦 Installation

1. **Clone or download this project**

2. **Install Python dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

   Or install individually:
   ```bash
   pip install opencv-python mediapipe numpy pygame
   ```

## 🚀 How to Run

1. Make sure your webcam is connected and working
2. Run the main script:
   ```bash
   python doomscrolling_alarm.py
   ```
3. Position yourself in front of the webcam
4. The system will start detecting your head position
5. Press **ESC** to exit

## 📖 How It Works

### Step-by-Step Explanation:

1. **Webcam Setup**
   - Opens your default webcam using OpenCV
   - Sets resolution to 640x480 for optimal performance

2. **Face Detection**
   - Uses MediaPipe Face Mesh to detect your face
   - Identifies 468 facial landmarks (points on your face)
   - Tracks these landmarks in real-time

3. **Head Angle Calculation**
   - Monitors three key points:
     - **Nose tip** (landmark 1)
     - **Chin** (landmark 175)
     - **Forehead center** (landmark 10)
   - Calculates the vertical distance between forehead and nose
   - When you look down, this distance increases
   - Converts this to a "head angle" value

4. **Doomscrolling Detection**
   - Continuously checks if head angle indicates "looking down"
   - Starts a timer when you begin looking down
   - If you look down for **20 seconds continuously**, triggers alarm
   - Resets timer immediately when you look up again

5. **Alarm System**
   - When doomscrolling is detected:
     - Plays a beep sound (using system sound or Pygame)
     - Displays red warning text: "STOP DOOMSCROLLING!"
     - Shows how long you've been looking down
   - Alarm repeats every 2 seconds while you continue looking down

6. **Visual Feedback**
   - Green text: "Looking up - Good!" when head is up
   - Orange text: Countdown timer when approaching 20 seconds
   - Red text: Warning message when alarm triggers
   - Colored dots on key facial landmarks (for debugging)

## 🎛️ Customization

You can adjust these values in the code:

- **`DOOMSCROLLING_THRESHOLD`** (line ~140): Change from 20 to any number of seconds
- **`threshold`** in `is_looking_down()` (line ~95): Adjust sensitivity (default 0.15)
  - Lower value = more sensitive (triggers sooner)
  - Higher value = less sensitive (requires more downward tilt)
- **`ALARM_COOLDOWN`** (line ~144): Time between alarm sounds (default 2 seconds)

## 🔧 Troubleshooting

### MediaPipe Import Error: "module 'mediapipe' has no attribute 'solutions'"

**This is the most common issue!** MediaPipe 0.10+ changed their API structure.

**Solution Options:**

1. **Reinstall MediaPipe (Recommended):**
   ```bash
   pip uninstall mediapipe
   pip install mediapipe
   ```
   Then run the script again. The updated code should handle both old and new APIs.

2. **If pip can't find mediapipe:**
   - Make sure you're using the correct Python environment
   - Try: `python -m pip install mediapipe`
   - If using a virtual environment, activate it first: `venv\Scripts\activate` (Windows) or `source venv/bin/activate` (Mac/Linux)
   - Check your Python version: `python --version` (should be 3.8+)

3. **If you have MediaPipe 0.10+ and solutions module is missing:**
   - The code has been updated to try multiple import methods
   - If it still fails, you may need to use the new Face Landmarker API (more complex)
   - Alternative: Install an older version that has solutions: `pip install 'mediapipe==0.9.3.0'` (if available)

4. **Windows Store Python Issues:**
   - If you're using Python from Windows Store, try installing Python from python.org instead
   - Or use a virtual environment to avoid conflicts

### Webcam not opening?
- Make sure no other application is using the webcam
- Try changing `cv2.VideoCapture(0)` to `cv2.VideoCapture(1)` if you have multiple cameras

### Face not detected?
- Ensure good lighting
- Face the camera directly
- Remove obstructions (glasses, masks, etc.)

### Alarm sound not working?
- On Windows, the code uses `winsound` which should work automatically
- On Mac/Linux, it falls back to Pygame sound generation
- If neither works, you'll see "Alarm triggered!" in the console

### Performance issues?
- Lower the webcam resolution in the code
- Close other applications using the camera
- Ensure you have a good processor (MediaPipe is optimized but still requires some power)

## 📝 Code Structure

```
doomscrolling_alarm.py
├── Imports and Setup
├── MediaPipe Face Mesh Initialization
├── Webcam Setup
├── Helper Functions
│   ├── calculate_head_angle() - Computes head tilt
│   ├── is_looking_down() - Determines if looking down
│   └── play_alarm() - Plays alarm sound
└── Main Detection Loop
    ├── Frame capture
    ├── Face detection
    ├── Head angle calculation
    ├── Doomscrolling detection logic
    ├── Alarm triggering
    └── Display output
```

## 🎓 Learning Points

This project demonstrates:
- **Computer Vision**: Real-time video processing
- **Facial Landmark Detection**: Using ML models for face tracking
- **Time-based Logic**: Tracking continuous states over time
- **User Interface**: Overlaying text and graphics on video
- **Event Handling**: Keyboard input and program control

## ⚠️ Privacy Note

This application runs entirely on your local machine. No video data is sent to any external servers. All processing happens in real-time on your computer.

## 📄 License

Free to use and modify for personal projects.

## 🤝 Contributing

Feel free to improve this project! Some ideas:
- Add different alarm sounds
- Create a GUI interface
- Add statistics tracking (how long you doomscroll per day)
- Support for multiple faces
- Machine learning model to improve detection accuracy

---

**Happy coding! Remember to take breaks and look up from your phone! 📱👆**
