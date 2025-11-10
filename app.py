from flask import Flask, Response
from ultralytics import YOLO
import cv2
import datetime

app = Flask(__name__)

# Load both models
face_model = YOLO('yolov8n-face.pt')  # detects only faces
object_model = YOLO('yolov8n.pt')     # detects phones, etc.

cap = cv2.VideoCapture(0)

def generate_frames():
    while True:
        success, frame = cap.read()
        if not success:
            break

        # ---- FACE DETECTION ----
        face_results = face_model(frame, verbose=False)
        face_detections = face_results[0].boxes
        face_count = 0

        for box in face_detections:
            cls = int(box.cls[0])
            label = face_model.names[cls]
            if label == 'face':
                face_count += 1
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                color = (0, 255, 0) if face_count == 1 else (0, 0, 255)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # ---- PHONE DETECTION ----
        phone_detected = False
        object_results = object_model(frame, verbose=False)
        object_detections = object_results[0].boxes

        for box in object_detections:
            cls = int(box.cls[0])
            label = object_model.names[cls]
            if label in ['cell phone', 'mobile phone', 'phone']:
                phone_detected = True
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 0), 2)
                cv2.putText(frame, "📱 Phone Detected!", (x1, y1 - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        # ---- STATUS TEXT ----
        if phone_detected:
            text = "🚨 Mobile Phone Detected!"
            color = (0, 255, 255)
        elif face_count == 0:
            text = "⚠️ No face detected!"
            color = (0, 0, 255)
        elif face_count == 1:
            text = "✅ One face detected"
            color = (0, 255, 0)
        else:
            text = f"🚨 Multiple faces detected ({face_count})!"
            color = (0, 0, 255)

        cv2.putText(frame, text, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        # ---- ENCODE FRAME ----
        _, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/')
def index():
    return "YOLOv8n-Face + Phone Proctoring Backend is running!"

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000)
