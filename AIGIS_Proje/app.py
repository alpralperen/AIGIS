import cv2
import time
import os
import sqlite3
import datetime
from flask import Flask, render_template, Response, jsonify
from ultralytics import YOLO

app = Flask(__name__)

MODEL_PATH = 'models/best.pt' 
SAVE_DIR = "static/captures"

if not os.path.exists(SAVE_DIR):
    os.makedirs(SAVE_DIR)

# Modeli Yükle
try:
    model = YOLO(MODEL_PATH)
    print("✅ Eğitilmiş model yüklendi.")
except:
    print("⚠️ best.pt bulunamadı, standart YOLOv8n kullanılıyor.")
    model = YOLO('yolov8n.pt')

# --- VERİTABANI KURULUMU ---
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

# names: ['boots', 'gloves', 'helmet', 'human', 'vest']
ID_BOOTS = 0
ID_GLOVES = 1
ID_HELMET = 2
ID_HUMAN = 3
ID_VEST = 4

last_alert_time = 0 

def detect_violations(frame):
    global last_alert_time
    
    # YOLO Tahmini
    results = model(frame, verbose=False)
    # Çizimleri kareye ekle
    annotated_frame = results[0].plot()

    detected_ids = results[0].boxes.cls.cpu().numpy().astype(int)
    
    violation_detected = False
    violation_type = ""

    # MANTIK: Sahada İNSAN var mı?
    if ID_HUMAN in detected_ids:
        
        has_helmet = ID_HELMET in detected_ids
        has_vest = ID_VEST in detected_ids
        
        # Kural 1: Baret Kontrolü
        if not has_helmet:
            violation_detected = True
            violation_type = "İHLAL: Baret Takılmamış!"
        
        # Kural 2: Yelek Kontrolü (Eğer baret varsa ama yelek yoksa bunu yaz)
        elif not has_vest:
            violation_detected = True
            violation_type = "İHLAL: Yelek Giyilmemiş!"
            
    # --- KAYIT İŞLEMİ ---
    # Eğer ihlal varsa ve son uyarıdan bu yana 5 saniye geçtiyse kaydet
    current_time = time.time()
    
    if violation_detected and (current_time - last_alert_time > 5):
        timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        filename = f"violation_{int(current_time)}.jpg"
        filepath = os.path.join(SAVE_DIR, filename)
        
        # O anki kareyi kaydet
        cv2.imwrite(filepath, annotated_frame)
        
        # Veritabanına Yaz
        conn = sqlite3.connect('aigis.db')
        c = conn.cursor()
        c.execute("INSERT INTO violations (type, timestamp, image_path) VALUES (?, ?, ?)",
                  (violation_type, timestamp, filepath))
        conn.commit()
        conn.close()
        
        last_alert_time = current_time
        print(f"🚨 {violation_type} - Kaydedildi: {timestamp}")

    return annotated_frame

# --- FLASK ROTLARI ---
@app.route('/')
def index():
    return render_template('index.html')

def generate_frames():
    cap = cv2.VideoCapture(0) # Bilgisayar kamerasını aç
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
            "image": row["image_path"]
        })
    return jsonify(data)

if __name__ == "__main__":
    app.run(debug=True, port=5000)