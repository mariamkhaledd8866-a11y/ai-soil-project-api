from flask import Flask, request, jsonify
import numpy as np
import pandas as pd
import pickle
import json
import sqlite3
import hashlib
import os
from datetime import datetime
import pytz

from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

import cloudinary
import cloudinary.uploader

from database import init_db

from dotenv import load_dotenv
load_dotenv()

app = Flask(__name__)

# ----------------------------
# Timezone (Egypt)
# ----------------------------
egypt_tz = pytz.timezone("Africa/Cairo")

def get_egypt_time():
    return datetime.now(egypt_tz).strftime("%Y-%m-%d %I:%M %p")

# ----------------------------
# Database Initialization
# ----------------------------
init_db()

# ----------------------------
# Cloudinary Configuration
# ----------------------------
cloudinary.config(
    cloud_name=os.getenv("CLOUD_NAME"),
    api_key=os.getenv("API_KEY"),
    api_secret=os.getenv("API_SECRET")
)

# ----------------------------
# Load Models
# ----------------------------
image_model = load_model("soil_image_model.h5")

with open("soil_model_full.pkl", "rb") as f:
    model_data = pickle.load(f)

rf_model = model_data["model"]
le_color = model_data["le_color"]
le_type = model_data["le_type"]
le_quality = model_data["le_quality"]
le_crop = model_data["le_crop"]

with open("image_classes.json") as f:
    class_dict = json.load(f)

classes = list(class_dict.keys())

# ----------------------------
# Helper Functions
# ----------------------------

def get_image_hash(path):
    with open(path, "rb") as f:
        return hashlib.md5(f.read()).hexdigest()


def validate_inputs(ph, moisture):
    if ph < 0 or ph > 14:
        return "pH must be between 0 and 14"
    if moisture < 0 or moisture > 100:
        return "Moisture must be between 0 and 100"
    return None


def predict_soil_from_image(path):
    img = image.load_img(path, target_size=(224, 224))
    img_array = image.img_to_array(img) / 255.0
    img_array = np.expand_dims(img_array, axis=0)

    prediction = image_model.predict(img_array)

    class_index = np.argmax(prediction)
    confidence = np.max(prediction)

    predicted_class = classes[class_index]

    if predicted_class == "NotSoil":
        return "No matching", confidence

    return predicted_class, confidence


def get_color(soil_type):
    if soil_type == "Clay":
        return "Black"
    elif soil_type == "Sand":
        return "Yellow"
    else:
        return "Brown"


# ----------------------------
# Database Functions
# ----------------------------

def check_history(color, ph, moisture, image_hash=None):

    conn = sqlite3.connect("history.db")
    cursor = conn.cursor()

    if image_hash:
        cursor.execute("""
            SELECT soil_type, soil_quality, crop, image_url, created_at
            FROM history WHERE image_hash=?
        """, (image_hash,))
    else:
        cursor.execute("""
            SELECT soil_type, soil_quality, crop, image_url, created_at
            FROM history WHERE color=? AND ph=? AND moisture=?
        """, (color, ph, moisture))

    result = cursor.fetchone()
    conn.close()
    return result


def save_history(color, ph, moisture, image_hash, image_url, soil_type, quality, crop):

    conn = sqlite3.connect("history.db")
    cursor = conn.cursor()

    created_at = get_egypt_time()

    cursor.execute("""
    INSERT INTO history
    (color,ph,moisture,image_hash,image_url,soil_type,soil_quality,crop,created_at)
    VALUES (?,?,?,?,?,?,?,?,?)
    """, (color, ph, moisture, image_hash, image_url, soil_type, quality, crop, created_at))

    conn.commit()
    conn.close()


# ----------------------------
# Routes
# ----------------------------

@app.route("/", methods=["GET"])
def home():
    return "API is working"


@app.route("/clear-history", methods=["DELETE"])
def clear_history():

    conn = sqlite3.connect("history.db")
    cursor = conn.cursor()

    cursor.execute("DELETE FROM history")
    cursor.execute("DELETE FROM sqlite_sequence WHERE name='history'")

    conn.commit()
    conn.close()

    return jsonify({"message": "History cleared successfully"})


@app.route("/predict", methods=["POST"])
def predict():

    try:

        if "ph" not in request.form or "moisture" not in request.form:
            return jsonify({"error": "ph and moisture required"}), 400

        ph = float(request.form["ph"])
        moisture = float(request.form["moisture"])

        error = validate_inputs(ph, moisture)
        if error:
            return jsonify({"error": error}), 400

        image_hash = None
        image_url = None

        has_image = "image" in request.files
        file = request.files.get("image")

        # ================= IMAGE MODE =================
        if has_image:

            if file.filename == "":
                return jsonify({"error": "Image is required"}), 400

            temp_path = "temp.jpg"
            file.save(temp_path)

            image_hash = get_image_hash(temp_path)

            existing = check_history(None, None, None, image_hash)
            if existing:
                os.remove(temp_path)
                return jsonify({
                    "source": {
                        "type": "history",
                        "timestamp": existing[4]
                    },
                    "soil_type": existing[0],
                    "soil_quality": existing[1],
                    "crop": existing[2],
                    "image_url": existing[3]
                })

            soil_type_img, confidence = predict_soil_from_image(temp_path)

            if soil_type_img == "No matching":
                os.remove(temp_path)
                return jsonify({
                    "error": "No matching soil type detected"
                }), 400

            soil_color = get_color(soil_type_img)

            upload_result = cloudinary.uploader.upload(temp_path)
            image_url = upload_result["secure_url"]

            os.remove(temp_path)

        # ================= MANUAL MODE =================
        else:

            if "color" not in request.form:
                return jsonify({"error": "color required"}), 400

            soil_color = request.form["color"]

            existing = check_history(soil_color, ph, moisture)
            if existing:
                return jsonify({
                    "source": {
                        "type": "history",
                        "timestamp": existing[4]
                    },
                    "soil_type": existing[0],
                    "soil_quality": existing[1],
                    "crop": existing[2],
                    "image_url": existing[3]
                })

        # ================= MODEL =================
        sample = pd.DataFrame({
            "Soil_Color": [soil_color],
            "pH": [ph],
            "SWC (%)": [moisture]
        })

        sample["Soil_Color"] = le_color.transform(sample["Soil_Color"])

        prediction = rf_model.predict(sample)

        soil_type = le_type.inverse_transform([prediction[0][0]])[0]
        quality = le_quality.inverse_transform([prediction[0][1]])[0]
        crop = le_crop.inverse_transform([prediction[0][2]])[0]

        save_history(
            soil_color,
            ph,
            moisture,
            image_hash,
            image_url,
            soil_type,
            quality,
            crop
        )

        return jsonify({
            "source": {
                "type": "model",
                "timestamp": get_egypt_time()
            },
            "soil_type": soil_type,
            "soil_quality": quality,
            "crop": crop,
            "image_url": image_url
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/history", methods=["GET"])
def history():

    conn = sqlite3.connect("history.db")
    cursor = conn.cursor()

    cursor.execute("SELECT * FROM history")
    rows = cursor.fetchall()

    conn.close()

    data = []

    for row in rows:
        data.append({
            "id": row[0],
            "color": row[1],
            "ph": row[2],
            "moisture": row[3],
            "image_url": row[5],
            "soil_type": row[6],
            "soil_quality": row[7],
            "crop": row[8],
            "created_at": row[9]
        })

    return jsonify(data)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)