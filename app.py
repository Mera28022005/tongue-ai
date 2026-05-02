import os
from datetime import datetime, timedelta
from flask import Flask, render_template, request, jsonify, url_for
from flask_sqlalchemy import SQLAlchemy
from ultralytics import YOLO

app = Flask(__name__)
app.secret_key = "tongue_ai_final_master_2026"

# --- CONFIG & DB ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, 'static', 'uploads')
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['SQLALCHEMY_DATABASE_URI'] = f'sqlite:///{os.path.join(BASE_DIR, "tongue_ai.db")}'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

db = SQLAlchemy(app)

# --- DATABASE MODELS ---
class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    full_name = db.Column(db.String(100))
    email = db.Column(db.String(100), unique=True, nullable=False)
    password = db.Column(db.String(100), nullable=False)
    age = db.Column(db.Integer)
    gender = db.Column(db.String(10))
    blood_group = db.Column(db.String(10), default="N/A")
    height = db.Column(db.String(10), default="N/A")
    weight = db.Column(db.String(10), default="N/A")
    mobile = db.Column(db.String(20))

class ScanHistory(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_email = db.Column(db.String(100), nullable=False)
    feature = db.Column(db.String(100))
    diagnosis = db.Column(db.Text)
    prevention = db.Column(db.Text)
    confidence = db.Column(db.String(10))
    image_path = db.Column(db.String(200))
    date = db.Column(db.DateTime, default=datetime.utcnow)

# --- YOLO MODEL LOAD ---
MODEL_PATH = r"C:/Users/merak/OneDrive/Desktop/tongue_diseases/runs/detect/train8/weights/best.pt"

try:
    model = YOLO(MODEL_PATH)
    print("✅ YOLO Model Loaded Successfully!")
except Exception as e:
    print(f"❌ YOLO Error: {e}")

# --- MEDICAL ADVICE ENGINE ---
def get_medical_advice(label):
    advice_repo = {
        "jiankangshe": {
            "diag": "Normal, healthy tongue showing balanced internal health.",
            "prevent": "1. Maintain consistent oral hygiene by brushing and tongue scraping.\n2. Stay hydrated with at least 2-3 liters of water daily.\n3. Follow a balanced diet rich in seasonal fruits and fiber.\n4. Practice regular physical activity to maintain optimal blood circulation.\n5. Ensure 7-8 hours of quality sleep to support natural body recovery."
        },
        "botaishe": {
            "diag": "Thin coating, often indicating an early shift in internal health or mild exhaustion.",
            "prevent": "1. Increase intake of steamed green vegetables and lean proteins.\n2. Avoid highly processed snacks and excessive refined sugars.\n3. Monitor your stress levels and incorporate light stretching exercises.\n4. Drink warm herbal infusions like ginger or chamomile tea.\n5. Maintain a regular eating schedule to stabilize digestive fire."
        },
        "hongshe": {
            "diag": "Red tongue indicating internal heat, inflammation, or possible infection.",
            "prevent": "1. Prioritize cooling foods such as cucumber, watermelon, and coconut water.\n2. Strictly avoid spicy, fried, and pungent foods that increase body heat.\n3. Stay in well-ventilated environments and avoid over-exposure to sun.\n4. Practice 'Sitali' cooling breath or deep mindful meditation.\n5. Consult a professional if the redness is accompanied by a sore throat or fever."
        },
        "zishe": {
            "diag": "Purple tongue suggests blood stasis, poor circulation, or low oxygen levels.",
            "prevent": "1. Engage in 30 minutes of cardiovascular exercise (walking/cycling) daily.\n2. Add anti-inflammatory spices like turmeric and garlic to your meals.\n3. Ensure your clothing is not too restrictive to allow free blood flow.\n4. Consider professional massage therapy to stimulate lymphatic drainage.\n5. If persistent, check your cardiovascular health with a specialist."
        },
        "pangdashe": {
            "diag": "Swollen tongue often linked to water retention or metabolic slowing.",
            "prevent": "1. Significantly limit salt and sodium intake to reduce fluid buildup.\n2. Avoid iced drinks and cold foods; prefer room temperature water.\n3. Include diuretic foods like barley, celery, or parsley in your diet.\n4. Get screened for potential thyroid or kidney function irregularities.\n5. Elevate your legs for 15 minutes daily to improve systemic drainage."
        },
        "shoushe": {
            "diag": "Thin or small tongue suggesting blood, energy (Qi), or fluid deficiency.",
            "prevent": "1. Consume iron-rich foods like spinach, lentils, and organic red meats.\n2. Incorporate nutrient-dense soups and bone broths into your weekly plan.\n3. Avoid excessive sweating or intense heat saunas that deplete fluids.\n4. Add healthy fats like Ghee, avocado, or nuts to nourish the tissues.\n5. Supplement with Vitamin B12 and Folate after medical consultation."
        },
        "hongdianshe": {
            "diag": "Red dots (Papillae) indicating intense localized heat or allergic reaction.",
            "prevent": "1. Drink cooling herbal teas like Peppermint or Chrysanthemum.\n2. Avoid alcohol, caffeine, and tobacco which exacerbate internal heat.\n3. Use a soft-bristled toothbrush to avoid irritating the tongue surface.\n4. Practice daily meditation to lower systemic inflammation caused by stress.\n5. Track your diet to identify potential hidden food allergies."
        },
        "liewenshe": {
            "diag": "Fissured or cracked tongue indicating chronic fluid loss or deep-seated heat.",
            "prevent": "1. Sip water consistently throughout the day rather than drinking large amounts at once.\n2. Avoid very salty, spicy, or acidic seasonings that irritate the cracks.\n3. Use alcohol-free mouthwash to prevent drying out the oral mucosa.\n4. Increase intake of Vitamin B-rich foods like whole grains and eggs.\n5. Check for underlying conditions like Sjögren's syndrome if dry mouth persists."
        },
        "chihenshe": {
            "diag": "Teeth marks (Scalloped edges) indicating Spleen Qi deficiency or chronic fatigue.",
            "prevent": "1. Chew every mouthful of food thoroughly (at least 20-30 times).\n2. Eat warm, cooked grains like oats or congee instead of raw salads.\n3. Limit the intake of dairy and heavy greasy foods that cause 'dampness'.\n4. Avoid drinking large amounts of liquid during meals to assist digestion.\n5. Ensure you have a consistent sleep routine, avoiding late-night work."
        },
        "baitaishe": {
            "diag": "White coating suggesting internal cold, poor digestion, or yeast overgrowth.",
            "prevent": "1. Limit raw foods, cold salads, and iced beverages completely.\n2. Use warming spices like cinnamon, black pepper, and cardamom in cooking.\n3. Incorporate probiotics (yogurt/kefir) to balance oral and gut flora.\n4. Ensure your feet and abdominal area are kept warm during cold weather.\n5. Clean your tongue gently but thoroughly every morning."
        },
        "huangtaishe": {
            "diag": "Yellow coating indicating 'Damp-Heat' often localized in the stomach or liver.",
            "prevent": "1. Cut out greasy, deep-fried, and high-fat foods immediately.\n2. Drink warm lemon water in the morning to stimulate liver detox.\n3. Increase consumption of bitter greens like arugula or kale.\n4. Avoid eating late at night; keep at least 3 hours between dinner and sleep.\n5. Monitor for signs of indigestion or acid reflux."
        },
        "heitaishe": {
            "diag": "Black or hairy coating indicating extreme heat, fungal infection, or heavy medication use.",
            "prevent": "1. **Immediate Action:** Schedule a consultation with a healthcare professional.\n2. Maintain strict oral hygiene, including brushing after every meal.\n3. Review current medications (like antibiotics) with your doctor.\n4. Increase fluid intake significantly to flush out systemic toxins.\n5. Avoid all forms of tobacco and chemical-heavy mouthwashes."
        },
        "huataishe": {
            "diag": "Greasy or slippery coating indicating phlegm or excessive moisture buildup.",
            "prevent": "1. Eliminate heavy dairy, refined flour, and sugary sweets from your diet.\n2. Incorporate bitter and pungent foods like radishes and onions.\n3. Engage in dry skin brushing or sauna therapy to move stagnation.\n4. Use a copper tongue scraper to remove the greasy film every morning.\n5. Practice vigorous exercise to 'sweat out' the internal dampness."
        },
        "shenquao": {
            "diag": "Kidney region indentation indicating low constitutional energy or adrenal fatigue.",
            "prevent": "1. Prioritize 'Sleep Hygiene' by being in bed before 11 PM.\n2. Keep your lower back and kidney area warm, especially in winter.\n3. Reduce intake of stimulants like coffee and energy drinks.\n4. Practice gentle 'Qi Gong' or Tai Chi to build internal reserves.\n5. Consume 'black' foods like black beans, sesame, and seaweed."
        },
        "xinfeitu": {
            "diag": "Heart/Lung region protrusion (Tip of tongue) indicating upper body heat or anxiety.",
            "prevent": "1. Practice 4-7-8 breathing exercises to calm the nervous system.\n2. Include raw honey and pear juice to moisten the lungs.\n3. Avoid environments with smoke, dust, or heavy pollution.\n4. Engage in light evening walks to clear the mind before sleep.\n5. Limit your intake of chocolate and red meat which can be 'heating'."
        }
    }
    return advice_repo.get(label.lower(), {
        "diag": "General pattern detected.",
        "prevent": "1. Maintain standard oral hygiene.\n2. Stay hydrated with water.\n3. Ensure balanced nutrition.\n4. Monitor symptoms weekly.\n5. Consult a doctor for persistent changes."
    })
# --- ROUTES ---

@app.route('/')
def index():
    return render_template('login.html')

@app.route('/register', methods=['POST'])
def register():
    data = request.json
    if User.query.filter_by(email=data.get('email')).first():
        return jsonify({"status": "error", "msg": "Email already registered"}), 400
    new_user = User(
        full_name=data.get('full_name'), email=data.get('email'), password=data.get('password'),
        age=data.get('age'), gender=data.get('gender'), blood_group=data.get('blood_group', 'N/A'),
        height=data.get('height', 'N/A'), weight=data.get('weight', 'N/A'), mobile=data.get('mobile', 'N/A')
    )
    db.session.add(new_user)
    db.session.commit()
    return jsonify({"status": "success"})

@app.route('/login', methods=['POST'])
def login():
    data = request.json
    email = data.get('email')
    password = data.get('password')
    is_admin_mode = data.get('isAdminMode', False)

    if is_admin_mode:
        if email == "admin@tongueai.com" and password == "admin123":
            return jsonify({"status": "admin_success"})
        return jsonify({"status": "error", "msg": "Invalid Administrative Credentials"}), 401
    
    user = User.query.filter_by(email=email, password=password).first()
    if user:
        return jsonify({"status": "success", "email": user.email, "name": user.full_name})
    return jsonify({"status": "error", "msg": "Invalid email or password"}), 401

@app.route('/admin-stats')
def admin_stats():
    total_scans = ScanHistory.query.count()
    total_users = User.query.count()
    week_ago = datetime.utcnow() - timedelta(days=7)
    weekly_scans = ScanHistory.query.filter(ScanHistory.date >= week_ago).count()
    
    stats = db.session.query(ScanHistory.feature, db.func.count(ScanHistory.feature)).group_by(ScanHistory.feature).all()
    chart_labels = [s[0] for s in stats]
    chart_data = [s[1] for s in stats]

    return jsonify({
        "total_scans": total_scans,
        "total_users": total_users,
        "weekly_scans": weekly_scans,
        "chart_labels": chart_labels,
        "chart_data": chart_data
    })

@app.route('/get-patient-info')
def get_patient_info():
    email = request.args.get('email')
    user = User.query.filter_by(email=email).first()
    if user:
        return jsonify({
            "status": "success",
            "patient_info": {
                "full_name": user.full_name, "email": user.email, "age": user.age,
                "gender": user.gender, "blood_group": user.blood_group,
                "height": user.height, "weight": user.weight, "mobile": user.mobile
            }
        })
    return jsonify({"status": "error", "msg": "User not found"}), 404

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files: 
        return jsonify({"status": "error", "msg": "No file uploaded"})
    
    file = request.files['file']
    email = request.form.get('email') 
    
    if not email: 
        return jsonify({"status": "error", "msg": "User email missing."})

    filename = f"{datetime.now().strftime('%Y%m%d%H%M%S')}.jpg"
    save_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    file.save(save_path)

    results = model.predict(save_path, conf=0.25)
    
    label = "jiankangshe"
    conf_val = 0.0

    if results:
        res = results[0]
        if hasattr(res, 'probs') and res.probs is not None:
            label = res.names[int(res.probs.top1)]
            conf_val = float(res.probs.top1conf) * 100
        elif len(res.boxes) > 0:
            label = model.names[int(res.boxes.cls[0])]
            conf_val = float(res.boxes.conf[0]) * 100

    advice = get_medical_advice(label)
    
    scan = ScanHistory(
        user_email=email, 
        feature=label, 
        diagnosis=advice['diag'],
        prevention=advice['prevent'], 
        confidence=f"{conf_val:.1f}%", 
        image_path=f"/static/uploads/{filename}"
    )
    db.session.add(scan)
    db.session.commit()

    return jsonify({
        "status": "success", 
        "feature": label,
        "diagnosis": advice['diag'],
        "prevention": advice['prevent'],
        "confidence": f"{conf_val:.1f}%",
        "image_url": f"/static/uploads/{filename}"
    })

@app.route('/get-history')
def get_history():
    email = request.args.get('email')
    scans = ScanHistory.query.filter_by(user_email=email).order_by(ScanHistory.date.desc()).all()
    history_list = [{"id": s.id, "date": s.date.strftime("%Y-%m-%d %H:%M"), "result": s.feature, "confidence": s.confidence} for s in scans]
    return jsonify({"status": "success", "history": history_list})

@app.route('/get-latest-report')
def get_latest_report():
    email = request.args.get('email')
    scan_id = request.args.get('id') 

    if not email:
        return jsonify({"status": "error", "msg": "Email missing"}), 400

    user = User.query.filter_by(email=email).first()
    
    if scan_id and scan_id not in ["undefined", ""]:
        scan = ScanHistory.query.filter_by(id=scan_id, user_email=email).first()
    else:
        scan = ScanHistory.query.filter_by(user_email=email).order_by(ScanHistory.date.desc()).first()
    
    if user and scan:
        return jsonify({
            "status": "success",
            "user": {
                "name": user.full_name, "age": user.age or "N/A", "gender": user.gender or "N/A",
                "blood_group": user.blood_group or "N/A", "height": user.height or "N/A",
                "weight": user.weight or "N/A", "allergies": "None Reported", "medications": "None Reported"
            },
            "scan": {
                "img": scan.image_path, "date": scan.date.strftime("%d %b %Y, %I:%M %p"),
                "label": scan.feature, "conf": scan.confidence, "diag": scan.diagnosis, "advice": scan.prevention
            }
        })
    return jsonify({"status": "error", "msg": "No scan history found"}), 404

# --- ADMIN DASHBOARD EXTRA ROUTES ---

@app.route('/admin-all-users')
def admin_all_users():
    users = User.query.all()
    user_list = []
    for u in users:
        user_list.append({
            "full_name": u.full_name, "email": u.email, "age": u.age,
            "gender": u.gender, "mobile": u.mobile
        })
    return jsonify(user_list)

@app.route('/admin-all-logs')
def admin_all_logs():
    logs = ScanHistory.query.order_by(ScanHistory.date.desc()).all()
    log_list = []
    for l in logs:
        log_list.append({
            "date": l.date.strftime("%Y-%m-%d %H:%M"),
            "user_email": l.user_email, "feature": l.feature,
            "confidence": l.confidence
        })
    return jsonify(log_list)

# --- GENERIC PAGE LOADER (Must be last) ---

@app.route('/<path:page>')
def serve_pages(page):
    if not page.endswith(".html"): page += ".html"
    try:
        return render_template(page)
    except:
        return "Page not found", 404

if __name__ == '__main__':
    with app.app_context():
        db.create_all()
    app.run(debug=True, port=5000)