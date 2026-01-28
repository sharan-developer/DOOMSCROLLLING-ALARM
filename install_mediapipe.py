"""
Helper script to install MediaPipe correctly
Run this if you're having issues with MediaPipe installation
"""

import subprocess
import sys

print("="*60)
print("MediaPipe Installation Helper")
print("="*60)
print("\nAttempting to install MediaPipe...\n")

# Try different installation methods
methods = [
    ["pip", "install", "mediapipe"],
    ["python", "-m", "pip", "install", "mediapipe"],
    ["pip", "install", "--upgrade", "mediapipe"],
    ["python", "-m", "pip", "install", "--upgrade", "mediapipe"],
]

for method in methods:
    print(f"Trying: {' '.join(method)}")
    try:
        result = subprocess.run(method, check=True, capture_output=True, text=True)
        print("SUCCESS! MediaPipe installed.")
        print("\nVerifying installation...")
        
        # Test import
        try:
            import mediapipe as mp
            print(f"✓ MediaPipe version: {mp.__version__}")
            
            # Test if solutions module exists
            try:
                mp.solutions.face_mesh
                print("✓ Legacy solutions API available")
                print("\nYou can now run: python doomscrolling_alarm.py")
            except AttributeError:
                print("⚠ Legacy solutions API not available")
                print("You may need to use the new Face Landmarker API")
                print("The code has been updated to handle this.")
            
            sys.exit(0)
        except ImportError as e:
            print(f"✗ Import failed: {e}")
            continue
            
    except subprocess.CalledProcessError as e:
        print(f"✗ Failed: {e.stderr}")
        continue
    except Exception as e:
        print(f"✗ Error: {e}")
        continue

print("\n" + "="*60)
print("Could not install MediaPipe automatically.")
print("="*60)
print("\nPlease try manually:")
print("1. Open a terminal/command prompt")
print("2. Run: pip install mediapipe")
print("3. If that fails, try: python -m pip install mediapipe")
print("4. If you're using a virtual environment, activate it first")
print("\nFor more help, visit: https://google.github.io/mediapipe/getting_started/python.html")
