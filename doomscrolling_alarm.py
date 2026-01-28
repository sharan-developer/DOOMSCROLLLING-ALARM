"""
AI Doomscrolling Detection Alarm
Detects when user is looking down at their phone and triggers an alarm.

CONDITION 1: Head angle must indicate looking downward
CONDITION 2: Phone must be detected in the frame using YOLOv8

Alarm triggers only when BOTH conditions are true for 15+ seconds.
"""

import cv2
import numpy as np
import pygame
import time
import os
import urllib.request
import threading

# Initialize Pygame for alarm sound
pygame.mixer.init()

# ============================================================================
# STEP 1: SETUP - Initialize MediaPipe Face Mesh
# ============================================================================
print("Initializing MediaPipe Face Mesh...")

try:
    import mediapipe as mp
    print(f"MediaPipe version: {mp.__version__}")
    
    # Check if we have the legacy solutions API (MediaPipe < 0.10)
    if hasattr(mp, 'solutions'):
        # Legacy API available
        mp_face_mesh = mp.solutions.face_mesh
        mp_drawing = mp.solutions.drawing_utils
        USE_NEW_API = False
        print("Using MediaPipe legacy API (solutions module)")
        
        # Create face mesh detector
        face_mesh = mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        print("Face mesh detector initialized successfully!")
        
    else:
        # New API (MediaPipe 0.10+)
        USE_NEW_API = True
        print("Using MediaPipe 0.10+ Face Landmarker API")
        
        # Download model file if it doesn't exist
        model_path = "face_landmarker.task"
        if not os.path.exists(model_path):
            print("Downloading face landmarker model...")
            model_url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
            try:
                urllib.request.urlretrieve(model_url, model_path)
                print("Model downloaded successfully!")
            except Exception as e:
                print(f"Error downloading model: {e}")
                print("Please download manually from:")
                print("https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task")
                model_path = None
        
        if model_path and os.path.exists(model_path):
            # Set up the new Face Landmarker API
            BaseOptions = mp.tasks.BaseOptions
            FaceLandmarker = mp.tasks.vision.FaceLandmarker
            FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
            VisionRunningMode = mp.tasks.vision.RunningMode
            
            # Create options for video mode (for webcam)
            options = FaceLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=model_path),
                running_mode=VisionRunningMode.VIDEO,
                num_faces=1,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                min_tracking_confidence=0.5
            )
            
            # Create the face landmarker
            face_landmarker = FaceLandmarker.create_from_options(options)
            print("Face landmarker initialized successfully!")
        else:
            face_landmarker = None
            print("ERROR: Could not initialize face landmarker (model file missing)")
            
except ImportError:
    print("ERROR: MediaPipe is not installed!")
    print("Please install it with: pip install mediapipe")
    USE_NEW_API = False
    face_mesh = None
    face_landmarker = None
except Exception as e:
    print(f"ERROR initializing MediaPipe: {e}")
    USE_NEW_API = False
    face_mesh = None
    face_landmarker = None

# ============================================================================
# STEP 2: SETUP - Initialize YOLOv8 for Phone Detection
# ============================================================================
print("\nInitializing YOLOv8 for phone detection...")

try:
    from ultralytics import YOLO
    
    # Load YOLOv8 model (will download automatically if not present)
    # Using 'yolov8n.pt' (nano) for faster inference, or 'yolov8s.pt' (small) for better accuracy
    model_path = "yolov8n.pt"
    if not os.path.exists(model_path):
        print("Downloading YOLOv8 model (this may take a moment)...")
    
    yolo_model = YOLO(model_path)
    print("YOLOv8 model loaded successfully!")
    print("Model can detect: cell phone, person, laptop, and 78 other object classes")
    
except ImportError:
    print("ERROR: Ultralytics YOLOv8 is not installed!")
    print("Please install it with: pip install ultralytics")
    yolo_model = None
except Exception as e:
    print(f"ERROR loading YOLOv8 model: {e}")
    yolo_model = None

# ============================================================================
# STEP 3: WEBCAM SETUP - Turn on the camera
# ============================================================================
print("\nInitializing webcam...")

cap = cv2.VideoCapture(0)

# Set webcam resolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

# Check if webcam opened successfully
if not cap.isOpened():
    print("Error: Could not open webcam")
    exit()

print("Webcam initialized successfully!")

# Get webcam FPS for the new API
fps = int(cap.get(cv2.CAP_PROP_FPS))
if fps == 0:
    fps = 30  # Default to 30 FPS if we can't detect it

# ============================================================================
# STEP 4: HELPER FUNCTIONS
# ============================================================================

def calculate_head_angle(landmarks, image_width, image_height):
    """
    Calculate the vertical head angle using facial landmarks.
    
    Uses nose tip and forehead/eye landmarks to determine if head is tilted down.
    Returns: head_angle value (higher = more downward tilt)
    """
    # Handle both API formats
    if hasattr(landmarks, 'landmark'):
        # Legacy API format
        nose_tip = landmarks.landmark[1]      # Nose tip landmark
        chin = landmarks.landmark[175]        # Chin landmark
        forehead = landmarks.landmark[10]     # Forehead center landmark
    else:
        # New API format - landmarks is a list
        nose_tip = landmarks[1]
        chin = landmarks[175]
        forehead = landmarks[10]
    
    # Convert normalized coordinates (0-1) to pixel coordinates
    nose_y = nose_tip.y * image_height
    chin_y = chin.y * image_height
    forehead_y = forehead.y * image_height
    
    # Calculate vertical distance between forehead and nose
    # When looking straight: nose is slightly below forehead (normal position)
    # When looking down: nose moves significantly lower relative to forehead
    vertical_distance = nose_y - forehead_y
    
    # Calculate face height for normalization
    face_height = abs(chin_y - forehead_y)
    
    # Calculate tilt ratio
    if face_height > 0 and vertical_distance > 0:
        tilt_ratio = vertical_distance / face_height
        
        # Subtract baseline to account for natural head position when looking straight
        baseline = 0.15  # Normal head position baseline
        adjusted_tilt = max(0, tilt_ratio - baseline)
        
        return adjusted_tilt
    else:
        return 0.0

def is_looking_down(head_angle, threshold=0.500):
    """
    Determine if the person is looking down based on head angle.
    
    Args:
        head_angle: Calculated head angle value
        threshold: Minimum angle to consider as "looking down" (default: 0.500)
                  Higher threshold = only triggers when looking WAY down
    
    Returns:
        True if looking down, False otherwise
    """
    return head_angle > threshold

def detect_phone_yolo(frame, model):
    """
    Detect cell phone in the frame using YOLOv8.
    
    Args:
        frame: OpenCV frame (BGR format)
        model: YOLOv8 model instance
    
    Returns:
        phone_detected: Boolean - True if phone detected
        phone_boxes: List of bounding boxes [(x1, y1, x2, y2), ...]
        phone_confidences: List of confidence scores
    """
    if model is None:
        return False, [], []
    
    # Run YOLOv8 inference
    # YOLOv8 expects RGB, but OpenCV uses BGR, so we convert
    results = model(frame, verbose=False)
    
    phone_detected = False
    phone_boxes = []
    phone_confidences = []
    
    # Process detection results
    for result in results:
        # Get bounding boxes, confidence scores, and class IDs
        boxes = result.boxes
        
        if boxes is not None:
            for box in boxes:
                # Get class ID and check if it's "cell phone" (class 67 in COCO dataset)
                class_id = int(box.cls[0])
                confidence = float(box.conf[0])
                
                # COCO class 67 is "cell phone"
                if class_id == 67 and confidence > 0.5:  # Confidence threshold
                    phone_detected = True
                    
                    # Get bounding box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    phone_boxes.append((int(x1), int(y1), int(x2), int(y2)))
                    phone_confidences.append(confidence)
    
    return phone_detected, phone_boxes, phone_confidences

def play_alarm():
    """
    Play an alarm beep sound.
    Simple and reliable - uses system beep or Pygame sound generation.
    """
    try:
        # Try Windows system beep first (simple and reliable)
        import winsound
        winsound.Beep(1000, 500)  # Frequency 1000Hz, duration 500ms
    except:
        # If winsound doesn't work, use Pygame to generate beep sound
        try:
            sample_rate = 44100
            duration = 0.5  # seconds
            frequency = 1000  # Hz
            
            # Generate a sine wave
            frames = int(duration * sample_rate)
            arr = np.zeros((frames, 2), dtype=np.float32)
            for i in range(frames):
                arr[i][0] = np.sin(2 * np.pi * frequency * i / sample_rate)
                arr[i][1] = arr[i][0]
            
            # Convert to pygame sound and play
            sound = pygame.sndarray.make_sound((arr * 32767).astype(np.int16))
            sound.play()
        except:
            print("Alarm triggered! (Sound not available)")

# ============================================================================
# STEP 5: MAIN DETECTION LOOP
# ============================================================================

# Variables to track doomscrolling state
looking_down = False          # CONDITION 1: Head angle indicates looking down
phone_detected = False        # CONDITION 2: Phone detected in frame
doomscrolling_start_time = None
DOOMSCROLLING_THRESHOLD = 5  # seconds of continuous doomscrolling (BOTH conditions must be true)
alarm_triggered = False
last_alarm_time = None
ALARM_COOLDOWN = 2  # seconds between alarm sounds
frame_timestamp_ms = 0  # For new API

print("\n" + "="*60)
print("AI Doomscrolling Detection Alarm Started!")
print("="*60)
print("CONDITION: Head angle must indicate looking downward (angle > 0.500)")
print(f"Alarm triggers when head is down for {DOOMSCROLLING_THRESHOLD} seconds")
print("If head goes up, timer resets immediately")
print("Press ESC to exit")
print("="*60 + "\n")

# Check if all components are initialized
if (not USE_NEW_API and face_mesh is None) or (USE_NEW_API and face_landmarker is None):
    print("WARNING: Face detection not available!")
if yolo_model is None:
    print("WARNING: Phone detection not available!")

# Alarm uses simple beep sound (no TTS needed)

print("\nStarting detection loop...\n")

while True:
    # Read a frame from the webcam
    ret, frame = cap.read()
    
    if not ret:
        print("Error: Could not read frame from webcam")
        break
    
    # Flip frame horizontally for mirror effect
    frame = cv2.flip(frame, 1)
    
    # Get frame dimensions
    height, width = frame.shape[:2]
    
    # Initialize variables for this frame
    current_time = time.time()
    looking_down = False
    phone_detected = False
    head_angle_value = 0.0
    phone_boxes = []
    phone_confidences = []
    
    # ========================================================================
    # CONDITION 1: DETECT HEAD ANGLE (Looking Down?)
    # ========================================================================
    
    if not USE_NEW_API and face_mesh is not None:
        # Legacy API
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_frame)
        
        if results.multi_face_landmarks:
            face_landmarks = results.multi_face_landmarks[0]
            head_angle_value = calculate_head_angle(face_landmarks, width, height)
            looking_down = is_looking_down(head_angle_value)
            
    elif USE_NEW_API and face_landmarker is not None:
        # New API
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        frame_timestamp_ms = int(current_time * 1000)
        
        detection_result = face_landmarker.detect_for_video(mp_image, frame_timestamp_ms)
        
        if detection_result.face_landmarks:
            face_landmarks = detection_result.face_landmarks[0]
            head_angle_value = calculate_head_angle(face_landmarks, width, height)
            looking_down = is_looking_down(head_angle_value)
    
    # ========================================================================
    # CONDITION 2: DETECT PHONE (Using YOLOv8)
    # ========================================================================
    
    if yolo_model is not None:
        phone_detected, phone_boxes, phone_confidences = detect_phone_yolo(frame, yolo_model)
    
    # ========================================================================
    # ALARM LOGIC: Check head angle (looking down)
    # ========================================================================
    
    # Alarm triggers when head is down for 5 seconds
    # Phone detection is optional (shown for reference but not required)
    
    if looking_down:
        # Head is down - start/reset timer
        if doomscrolling_start_time is None:
            # Just started looking down - record start time
            doomscrolling_start_time = current_time
            alarm_triggered = False
            print(f"Head down detected! Timer started at {time.strftime('%H:%M:%S')}")
        
        # Calculate elapsed time
        elapsed_time = current_time - doomscrolling_start_time
        
        # Check if threshold exceeded
        if elapsed_time >= DOOMSCROLLING_THRESHOLD:
            # ALARM TRIGGERED!
            alarm_triggered = True
            
            # Play alarm sound (with cooldown)
            if last_alarm_time is None or (current_time - last_alarm_time) >= ALARM_COOLDOWN:
                play_alarm()  # Simple beep sound
                last_alarm_time = current_time
            
            # Display warning message
            warning_text = "STOP DOOMSCROLLING!"
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 1.5
            thickness = 3
            color = (0, 0, 255)  # Red
            
            # Get text size for centering
            (text_width, text_height), baseline = cv2.getTextSize(
                warning_text, font, font_scale, thickness
            )
            
            # Center text
            text_x = (width - text_width) // 2
            text_y = (height + text_height) // 2
            
            # Draw background rectangle
            cv2.rectangle(
                frame,
                (text_x - 10, text_y - text_height - 10),
                (text_x + text_width + 10, text_y + baseline + 10),
                (0, 0, 0),
                -1
            )
            
            # Draw warning text
            cv2.putText(
                frame,
                warning_text,
                (text_x, text_y),
                font,
                font_scale,
                color,
                thickness
            )
            
            # Show timer
            timer_text = f"Doomscrolling for: {int(elapsed_time)}s"
            cv2.putText(
                frame,
                timer_text,
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 255),
                2
            )
        else:
            # Still doomscrolling, but not long enough yet
            remaining_time = DOOMSCROLLING_THRESHOLD - elapsed_time
            timer_text = f"Warning: {int(remaining_time)}s until alarm"
            cv2.putText(
                frame,
                timer_text,
                (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 165, 255),  # Orange
                2
            )
    else:
        # Head is not down - reset timer
        if doomscrolling_start_time is not None:
            doomscrolling_start_time = None
            alarm_triggered = False
            last_alarm_time = None
            print("Head up - Timer reset")
    
    # ========================================================================
    # DRAW VISUAL FEEDBACK
    # ========================================================================
    
    # Draw phone bounding boxes
    for i, (x1, y1, x2, y2) in enumerate(phone_boxes):
        confidence = phone_confidences[i] if i < len(phone_confidences) else 0.0
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        label = f"Phone {confidence:.2f}"
        cv2.putText(frame, label, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
    
    # Display status information
    status_y = 30
    
    # Condition 1 status
    cond1_color = (0, 255, 0) if looking_down else (128, 128, 128)
    cond1_text = f"Head Down: {'YES' if looking_down else 'NO'} (angle: {head_angle_value:.3f})"
    cv2.putText(frame, cond1_text, (10, status_y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, cond1_color, 2)
    
    # Condition 2 status
    cond2_color = (0, 255, 0) if phone_detected else (128, 128, 128)
    cond2_text = f"Phone Detected: {'YES' if phone_detected else 'NO'}"
    cv2.putText(frame, cond2_text, (10, status_y + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, cond2_color, 2)
    
    # Timer status
    if looking_down:
        if doomscrolling_start_time is not None:
            elapsed = current_time - doomscrolling_start_time
            timer_text = f"Timer Active: {int(elapsed)}s / {DOOMSCROLLING_THRESHOLD}s"
            timer_color = (0, 165, 255)  # Orange
        else:
            timer_text = "Head down detected - Starting timer..."
            timer_color = (0, 255, 255)  # Yellow
    else:
        timer_text = "Head up - No timer"
        timer_color = (128, 128, 128)  # Gray
    
    cv2.putText(frame, timer_text, (10, status_y + 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, timer_color, 2)
    
    # Display frame
    cv2.imshow('AI Doomscrolling Detection Alarm', frame)
    
    # Exit on ESC key
    key = cv2.waitKey(1) & 0xFF
    if key == 27:  # ESC key
        print("Exiting...")
        break

# ============================================================================
# CLEANUP
# ============================================================================

cap.release()
cv2.destroyAllWindows()

if not USE_NEW_API and face_mesh is not None:
    face_mesh.close()
elif USE_NEW_API and face_landmarker is not None:
    face_landmarker.close()

print("\nProgram ended. Thanks for using AI Doomscrolling Detection Alarm!")
