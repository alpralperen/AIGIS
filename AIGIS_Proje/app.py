import cv2
import time
import os
import sqlite3
import datetime
from flask import Flask, render_template, Response, jsonify
from ultralytics import YOLO

app = Flask(__name__)

# --- AYARLAR ---
MODEL_PATH = 'models/best.pt' 
SAVE_DIR = "static/captures"

if not os.path.exists(SAVE_DIR):
    os.makedirs(SAVE_DIR)

# Modeli Yükle
try:
    model = YOLO(MODEL_PATH)
    print("✅ Özel model yüklendi.")
except:
    print("⚠️ best.pt bulunamadı, standart model kullanılıyor.")
    model = YOLO('yolov8n.pt')

# --- VERİTABANI ---
def init_db():
    conn = sqlite3.connect('aigis.db')
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS violations
                 (id INTEGER PRIMARY KEY AUTOINCREMENT,
                  type TEXT,
                  timestamp TEXT,
                  image_path TEXT)''')
    conn.commit()
    conn.close()

init_db()

# --- YAPAY ZEKA MANTIĞI ---
# ID Listesi: 0:boots, 1:gloves, 2:helmet, 3:human, 4:vest
ID_BOOTS, ID_GLOVES, ID_HELMET, ID_HUMAN, ID_VEST = 0, 1, 2, 3, 4

last_alert_time = 0 

def detect_violations(frame):
    global last_alert_time
    results = model(frame, verbose=False)
    annotated_frame = results[0].plot()
    
    detected_ids = results[0].boxes.cls.cpu().numpy().astype(int)
    violation_detected = False
    violation_type = ""

    # Mantık: İnsan var ama (Kask YOK veya Yelek YOK)
    if ID_HUMAN in detected_ids:
        has_helmet = ID_HELMET in detected_ids
        has_vest = ID_VEST in detected_ids
        
        if not has_helmet:
            violation_detected = True
            violation_type = "Baret Takılmamış"
        elif not has_vest:
            violation_detected = True
            violation_type = "Yelek Giyilmemiş"

    # Kayıt İşlemi
    current_time = time.time()
    if violation_detected and (current_time - last_alert_time > 5):
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        filename = f"violation_{int(current_time)}.jpg"
        # Resim yolunu 'static/' olmadan kaydediyoruz ki HTML'de rahat kullanalım
        db_path = f"captures/{filename}" 
        full_path = os.path.join(SAVE_DIR, filename)
        
        cv2.imwrite(full_path, annotated_frame)
        
        conn = sqlite3.connect('aigis.db')
        c = conn.cursor()
        c.execute("INSERT INTO violations (type, timestamp, image_path) VALUES (?, ?, ?)",
                  (violation_type, timestamp, db_path))
        conn.commit()
        conn.close()
        
        last_alert_time = current_time
        print(f"🚨 {violation_type} Kaydedildi!")

    return annotated_frame

# --- SAYFA YÖNLENDİRMELERİ (ROUTING) ---

@app.route('/')
def ana_sayfa():
    return render_template('index.html')

@app.route('/index.html')
def index_redirect():
    return render_template('index.html')

@app.route('/yonetim.html')
def yonetim():
    return render_template('yonetim.html')

@app.route('/panel.html')
def panel():
    return render_template('panel.html')

# --- VİDEO VE DATA API ---

def generate_frames():
    cap = cv2.VideoCapture(0)
    while True:
        success, frame = cap.read()
        if not success:
            break
        frame = detect_violations(frame)
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/data')
def get_data():
    conn = sqlite3.connect('aigis.db')
    conn.row_factory = sqlite3.Row
    c = conn.cursor()
    c.execute("SELECT * FROM violations ORDER BY id DESC LIMIT 10")
    rows = c.fetchall()
    conn.close()
    
    data = []
    for row in rows:
        data.append({
            "id": row["id"],
            "type": row["type"],
            "timestamp": row["timestamp"],
            "image": row["image_path"] # static/captures/... dönecek
        })
    return jsonify(data)

if __name__ == "__main__":
    app.run(debug=True, port=5000)