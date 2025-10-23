import os
import json
import torch
import torch.nn as nn
from torchvision import models, transforms
from flask import Flask, request, render_template, url_for, redirect, flash
from werkzeug.utils import secure_filename
from flask_mail import Mail, Message
from PIL import Image
import cv2
import numpy as np
from collections import Counter
from datetime import datetime
from apscheduler.schedulers.background import BackgroundScheduler

# === Flask Setup ===
app = Flask(__name__)
app.secret_key = 'f3956c777cebc566ffb95408917364c2'  # For flashing messages

UPLOAD_FOLDER = 'static/uploads'
MODEL_PATH = 'model/coconut_effnet.pth'
DISEASE_JSON_PATH = 'disease_info.json'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# === Mail Configuration ===
app.config['MAIL_SERVER'] = 'smtp.gmail.com'
app.config['MAIL_PORT'] = 587
app.config['MAIL_USE_TLS'] = True
app.config['MAIL_USERNAME'] = 'v9630094@gmail.com'      # 🔹 Your Gmail
app.config['MAIL_PASSWORD'] = 'rtwt opco zptt jwvz'     # 🔹 Gmail App Password
mail = Mail(app)

# === Device Configuration ===
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# === Load Trained EfficientNet-B0 Model ===
checkpoint = torch.load(MODEL_PATH, map_location=device)
class_names = checkpoint['class_names']

model = models.efficientnet_b0(pretrained=False)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, len(class_names))
model.load_state_dict(checkpoint['model_state_dict'])
model.to(device)
model.eval()

# === Image Transformations ===
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# === Normalize Disease JSON Keys ===
def normalize_key(name):
    return ''.join(e.lower() for e in name.strip() if e.isalnum())

# === Load disease details from JSON ===
with open(DISEASE_JSON_PATH, 'r') as f:
    raw_disease_details = json.load(f)

disease_details = {
    normalize_key(key): value for key, value in raw_disease_details.items()
}

# === Config ===
REGION_GRID = (2, 2)
CONFIDENCE_THRESHOLD = 0.4

# === Daily Click Tracking ===
daily_stats = {
    "count": 0,
    "timestamps": []
}

def log_click():
    daily_stats["count"] += 1
    daily_stats["timestamps"].append(datetime.now().strftime("%H:%M:%S"))

def send_daily_report():
    if daily_stats["count"] == 0:
        return  # no clicks today

    try:
        msg = Message("📊 Daily Click Report - Coconut Disease Detection",
                      sender=app.config['MAIL_USERNAME'],
                      recipients=['tdaitech@gmail.com'])

        times = "\n".join(daily_stats["timestamps"])
        msg.body = f"""
Daily Click Report:

Total Clicks Today: {daily_stats['count']}

Times:
{times}
"""
        mail.send(msg)
        print("✅ Daily report sent!")

        # reset stats after sending
        daily_stats["count"] = 0
        daily_stats["timestamps"] = []

    except Exception as e:
        print("❌ Error sending daily report:", str(e))

# === APScheduler for Daily Report at 23:59 ===
scheduler = BackgroundScheduler(daemon=True)
scheduler.add_job(send_daily_report, 'cron', hour=23, minute=59)
scheduler.start()

# === Utility: Split image into subregions ===
def split_image_regions(image, grid=(2, 2)):
    width, height = image.size
    w_step = width // grid[0]
    h_step = height // grid[1]
    regions = []
    for i in range(grid[0]):
        for j in range(grid[1]):
            left = i * w_step
            top = j * h_step
            right = left + w_step
            bottom = top + h_step
            region = image.crop((left, top, right, bottom))
            regions.append(region)
    return regions

# === Home Page ===
@app.route('/')
def index():
    return render_template('index.html')

# === Image Prediction ===
@app.route('/predict', methods=['POST'])
def predict_image():
    log_click()  # ✅ log click
    if 'image' not in request.files:
        flash("❌ No image uploaded", "danger")
        return redirect('/')

    file = request.files['image']
    if file.filename == '':
        flash("❌ No file selected", "danger")
        return redirect('/')

    filename = secure_filename(file.filename)
    image_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(image_path)

    image = Image.open(image_path).convert('RGB')
    sub_images = split_image_regions(image, REGION_GRID)

    best_conf = 0.0
    best_label = None

    for region in sub_images:
        image_tensor = transform(region).unsqueeze(0).to(device)
        with torch.no_grad():
            outputs = model(image_tensor)
            probs = torch.nn.functional.softmax(outputs, dim=1)
            conf, predicted = torch.max(probs, 1)
            if conf.item() >= CONFIDENCE_THRESHOLD and conf.item() > best_conf:
                best_conf = conf.item()
                best_label = class_names[predicted.item()].strip()

    if not best_label:
        flash("⚠️ No disease confidently detected in image.", "warning")
        return redirect('/')

    if best_label.lower() == "healthy":
        final_label = "Healthy"
    else:
        final_label = best_label

    norm_label = normalize_key(final_label)
    raw_details = disease_details.get(norm_label, {})

    diseases_info = [{
        "label": final_label,
        "details": {
            "explanation": raw_details.get("explanation", f"The image shows signs of '{final_label}'." ),
            "water": raw_details.get("water", "N/A"),
            "fertilizer": raw_details.get("fertilizer", "N/A"),
            "medicine": raw_details.get("medicine", ["N/A"]),
            "organic_medicine": raw_details.get("organic_medicine", ["N/A"]),
            "prevention": raw_details.get("prevention", "N/A"),
        }
    }]

    image_url = url_for('static', filename='uploads/' + filename)
    return render_template('index.html',
                           multi_predictions=diseases_info,
                           image_url=image_url)

# === Video Prediction ===
@app.route('/predict_video', methods=['POST'])
def predict_video():
    log_click()  # ✅ log click
    if 'video' not in request.files:
        flash("❌ No video uploaded", "danger")
        return redirect('/')

    file = request.files['video']
    if file.filename == '':
        flash("❌ No file selected", "danger")
        return redirect('/')

    filename = secure_filename(file.filename)
    video_path = os.path.join(UPLOAD_FOLDER, filename)
    file.save(video_path)

    cap = cv2.VideoCapture(video_path)
    frame_rate = cap.get(cv2.CAP_PROP_FPS)
    frame_interval = int(frame_rate) if frame_rate > 0 else 10

    all_predictions = []
    frame_count = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % frame_interval == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            brightness = np.mean(gray)
            if brightness < 40 or brightness > 220:
                frame_count += 1
                continue

            pil_image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            sub_images = split_image_regions(pil_image, REGION_GRID)

            for region in sub_images:
                image_tensor = transform(region).unsqueeze(0).to(device)
                with torch.no_grad():
                    outputs = model(image_tensor)
                    probs = torch.nn.functional.softmax(outputs, dim=1)
                    conf, predicted = torch.max(probs, 1)
                    if conf.item() >= CONFIDENCE_THRESHOLD:
                        label = class_names[predicted.item()].strip()
                        all_predictions.append(label)

        frame_count += 1

    cap.release()
    os.remove(video_path)

    if not all_predictions:
        flash("⚠️ No diseases detected with confidence in video.", "warning")
        return redirect('/')

    label_counter = Counter(all_predictions)
    most_common_labels = [label for label, count in label_counter.items() if count >= 2]
    if not most_common_labels:
        most_common_labels = list(label_counter.keys())

    if any(l.lower() == "healthy" for l in most_common_labels):
        most_common_labels = ["Healthy"]

    diseases_info = []
    for label in most_common_labels:
        norm_label = normalize_key(label)
        raw_details = disease_details.get(norm_label, {})
        diseases_info.append({
            "label": label,
            "details": {
                "explanation": raw_details.get("explanation", f"The video shows signs of '{label}'." ),
                "water": raw_details.get("water", "N/A"),
                "fertilizer": raw_details.get("fertilizer", "N/A"),
                "medicine": raw_details.get("medicine", ["N/A"]),
                "organic_medicine": raw_details.get("organic_medicine", ["N/A"]),
                "prevention": raw_details.get("prevention", "N/A"),
            }
        })

    return render_template('index.html',
                           multi_predictions=diseases_info,
                           image_url=None)

# === Contact Form Submission ===
@app.route('/send_email', methods=['POST'])
def send_email():
    log_click()  # ✅ log click
    name = request.form.get('name')
    email = request.form.get('email')
    message = request.form.get('message')
    photo = request.files.get('photo')

    if not (name and email and message):
        flash("❗ Please fill all fields.", "warning")
        return redirect('/')

    try:
        msg = Message("🌴 New Contact Request - Coconut Disease Detection",
                      sender=app.config['MAIL_USERNAME'],
                      recipients=['tdaitech@gmail.com'])
        msg.body = f"""
You have a new contact request:

Name: {name}
Email: {email}
Message: {message}
"""

        if photo and photo.filename != '':
            filename = secure_filename(photo.filename)
            filepath = os.path.join(UPLOAD_FOLDER, filename)
            photo.save(filepath)

            with open(filepath, 'rb') as f:
                msg.attach(filename, "image/jpeg", f.read())

        mail.send(msg)

        reply = Message("✅ Thank you for contacting us!",
                        sender=app.config['MAIL_USERNAME'],
                        recipients=[email])
        reply.body = f"Hi {name},\n\nWe have received your message. Our team will get back to you shortly.\n\nBest regards,\nTDA Technology"
        mail.send(reply)

        flash("✅ Message sent successfully!", "success")
    except Exception as e:
        print("Mail error:", str(e))
        flash("❌ Failed to send message. Try again later.", "danger")

    return redirect('/')

# === Run Server ===
if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000, debug=True)
