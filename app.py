import os
import json
import base64
from flask import Flask, render_template, request, redirect, url_for, flash
from flask_login import (
    LoginManager, login_user, logout_user, login_required, current_user
)
from werkzeug.utils import secure_filename

from database.db import db, User
from ai.pipeline import ResumeToJobsPipeline
from ai.face_verification_agent import FaceVerificationAgent

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = "/tmp/uploads" if os.environ.get("VERCEL") else os.path.join(BASE_DIR, "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

app = Flask(__name__)
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "dev-secret-change-me")
# On Vercel (and other serverless platforms) only /tmp is writable, and it's
# wiped between invocations, so accounts/saved dashboards won't persist there.
# Locally, the database still lives in database/app.db as before.
if os.environ.get("VERCEL"):
    db_path = "/tmp/app.db"
else:
    db_path = os.path.join(BASE_DIR, "database", "app.db")

app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///" + db_path
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
app.config["MAX_CONTENT_LENGTH"] = 8 * 1024 * 1024  # 8 MB max upload

db.init_app(app)

pipeline = ResumeToJobsPipeline()
face_agent = FaceVerificationAgent()

login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = "login"


@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))


with app.app_context():
    db.create_all()


def decode_data_url(data_url):
    """Decodes a base64 data URL (e.g. 'data:image/png;base64,...') sent by
    the face-capture widget into raw image bytes. Returns None if the field
    was empty or malformed."""
    if not data_url or "," not in data_url:
        return None
    try:
        _, encoded = data_url.split(",", 1)
        return base64.b64decode(encoded)
    except (ValueError, base64.binascii.Error):
        return None


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form["name"].strip()
        email = request.form["email"].strip().lower()
        password = request.form["password"]
        gender = request.form.get("gender", "").strip() or None
        face_image_data = request.form.get("face_image_data", "").strip()

        if User.query.filter_by(email=email).first():
            flash("An account with that email already exists.", "error")
            return redirect(url_for("register"))

        user = User(name=name, email=email, gender=gender)
        user.set_password(password)
        db.session.add(user)
        db.session.commit()

        face_message = None
        image_bytes = decode_data_url(face_image_data)
        if image_bytes:
            processed = face_agent.process_enrollment_photo(image_bytes)
            if processed:
                user.face_encoding = processed
                db.session.commit()
                face_message = "Face verification set up — you'll confirm it's you at your next login."
            else:
                face_message = "Account created, but we couldn't detect a clear face in that photo, so face login wasn't set up. You can add it later."

        login_user(user)
        flash(face_message or "Account created. Upload your resume to see your matches.", "success")
        return redirect(url_for("home"))

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        email = request.form["email"].strip().lower()
        password = request.form["password"]
        user = User.query.filter_by(email=email).first()

        if user and user.check_password(password):
            login_user(user)
            if user.face_encoding:
                return redirect(url_for("verify_face"))
            return redirect(url_for("dashboard"))

        flash("Invalid email or password.", "error")
        return redirect(url_for("login"))

    return render_template("login.html")


@app.route("/logout")
@login_required
def logout():
    logout_user()
    return redirect(url_for("home"))


@app.route("/verify-face", methods=["GET", "POST"])
@login_required
def verify_face():
    if request.method == "POST":
        image_bytes = decode_data_url(request.form.get("face_image_data", ""))
        if not image_bytes:
            flash("No photo was captured. Try again with your camera or upload a photo.", "error")
            return redirect(url_for("verify_face"))

        registered_faces = [
            (u.id, u.face_encoding)
            for u in User.query.filter(User.face_encoding.isnot(None)).all()
        ]
        matched, reason = face_agent.verify(image_bytes, current_user.id, registered_faces)

        if matched:
            flash("Face verified — this matches your registered photo.", "success")
        elif reason == "no_face_detected":
            flash("Couldn't detect a face in that photo. Try better lighting, or skip for now.", "error")
        else:
            flash("Couldn't confirm a match with your registered photo. You can try again or skip for now.", "error")

        return redirect(url_for("dashboard"))

    return render_template("verify_face.html")


@app.route("/face-settings", methods=["GET", "POST"])
@login_required
def face_settings():
    if request.method == "POST":
        image_bytes = decode_data_url(request.form.get("face_image_data", ""))
        if not image_bytes:
            flash("No photo was captured. Try again with your camera or upload a photo.", "error")
            return redirect(url_for("face_settings"))

        processed = face_agent.process_enrollment_photo(image_bytes)
        if not processed:
            flash("Couldn't detect a clear face in that photo. Try better lighting and try again.", "error")
            return redirect(url_for("face_settings"))

        current_user.face_encoding = processed
        db.session.commit()
        flash("Face login updated.", "success")
        return redirect(url_for("dashboard"))

    return render_template("face_settings.html")


@app.route("/upload", methods=["POST"])
def upload():
    file = request.files.get("resume")
    if not file or file.filename == "":
        flash("Please choose a PDF resume to upload.", "error")
        return redirect(url_for("home"))

    if not file.filename.lower().endswith(".pdf"):
        flash("Only PDF resumes are supported right now.", "error")
        return redirect(url_for("home"))

    filename = secure_filename(file.filename)
    filepath = os.path.join(UPLOAD_DIR, filename)
    file.save(filepath)

    profile, jobs, mode = pipeline.run(filepath)

    if current_user.is_authenticated:
        current_user.profile_json = json.dumps({"profile": profile, "jobs": jobs, "mode": mode})
        db.session.commit()
        return redirect(url_for("dashboard"))

    # Not logged in: show results for this one session without saving.
    return render_template("dashboard.html", profile=profile, jobs=jobs, mode=mode, gender=None)


@app.route("/agent-status")
def agent_status():
    """Transparency endpoint listing the local ML/DL agents in the pipeline.
    No API key or subscription is required — everything runs locally."""
    return {
        "ai_available": pipeline.is_ai_available(),
        "agents": [
            {"name": "NLP Extraction Agent", "type": "Machine Learning (TF-IDF + cosine similarity)"},
            {"name": "Neural Year Classifier Agent", "type": "Deep Learning (multi-layer neural network)"},
            {"name": "ML Job Matching Agent", "type": "Machine Learning (TF-IDF + cosine similarity ranking)"},
            {"name": "Face Verification Agent", "type": "Machine Learning (OpenCV LBPH face recognition)"},
        ],
    }


@app.route("/dashboard")
@login_required
def dashboard():
    if not current_user.profile_json:
        return render_template("dashboard.html", profile=None, jobs=None, mode=None, gender=current_user.gender)

    data = json.loads(current_user.profile_json)
    return render_template(
        "dashboard.html",
        profile=data["profile"],
        jobs=data["jobs"],
        mode=data.get("mode"),
        gender=current_user.gender,
    )


if __name__ == "__main__":
    app.run(debug=True)
