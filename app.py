from flask import Flask, render_template, request
import os
import pdfplumber
import pandas as pd
import re
import spacy
import uuid
from functools import lru_cache
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from werkzeug.utils import secure_filename

app = Flask(__name__)

app.config['MAX_CONTENT_LENGTH'] = 5 * 1024 * 1024

UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
ALLOWED_EXTENSIONS = {"pdf"}

def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS

# Load AI models
@lru_cache(maxsize=1)
def load_models():
    nlp = spacy.load("en_core_web_sm")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    return nlp, model

nlp, model = load_models()

skills_db = [
    "python","java","c++","machine learning","deep learning","sql",
    "html","css","javascript","react","django","flask","nlp",
    "data analysis","pandas","numpy","tableau","power bi"
]

# ---------------- NAME ----------------
def extract_name(text):

    # ---------- STEP 1: take only header ----------
    lines = text.split("\n")[:15]   # ONLY TOP PART OF RESUME
    header = "\n".join(lines)

    # remove emails and phone numbers
    header = re.sub(r'\S+@\S+', ' ', header)
    header = re.sub(r'(?:\+91[\-\s]?)?[6-9]\d{9}', ' ', header)

    # remove common section headings
    blacklist_words = [
    "resume","curriculum","vitae","profile","objective",
    "education","skills","projects","experience","summary",
    "career","declaration","internship","certification",
    "board","university","college","school","institute",
    "intermediate","btech","b.tech","be","b.e","ssc","hsc",
    "address","phone","email"
]

    clean_lines = []
    for line in lines:
        line = line.strip()
        if len(line) < 3:
            continue
        if any(word in line.lower() for word in blacklist_words):
            continue
        clean_lines.append(line)

    # ---------- STEP 2: heuristic detection (MOST IMPORTANT) ----------
    for line in clean_lines:

        # Candidate names usually:
        # 2 to 4 words
        # alphabets only
        # medium length
        words = line.split()

        if 2 <= len(words) <= 4:
            if line.replace(" ", "").isalpha():
                if 5 < len(line) < 35:
                    return line.title()

    # ---------- STEP 3: spaCy fallback ----------
    doc = nlp(header)
    for ent in doc.ents:
        if ent.label_ == "PERSON":
            return ent.text.title()

    return "Not Found"


# ---------------- EMAIL ----------------
def extract_email(text):
    match = re.findall(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,4}", text)
    return match[0] if match else "Not Found"


def skill_match_score(resume_text, job_desc):

    resume_text = resume_text.lower()
    job_desc = job_desc.lower()

    matched = 0
    total = 0

    for skill in skills_db:
        if skill in job_desc:
            total += 1
            if skill in resume_text:
                matched += 1

    if total == 0:
        return 0

    return (matched / total) * 100
# ---------------- SIMILARITY ----------------
def calculate_similarity(resume_text, job_desc):

    if job_desc.strip() == "":
        return 0

    resume_text = resume_text.lower()

    # remove garbage sections
    resume_text = re.sub(r'declaration.*', '', resume_text)
    resume_text = re.sub(r'hobbies.*', '', resume_text)
    resume_text = re.sub(r'personal details.*', '', resume_text)

    resume_text = resume_text[:2000]

    embeddings = model.encode([resume_text, job_desc], convert_to_tensor=False)
    similarity = cosine_similarity([embeddings[0]],[embeddings[1]])[0][0]

    return round(similarity * 100,2)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload():

    job_description = request.form["jobdesc"]
    files = request.files.getlist("resumes")

    results = []

    for file in files:

        # Skip empty file
        if file.filename == "":
            continue

        # Allow only PDF
        if not allowed_file(file.filename):
            continue

        # Secure filename
        filename = secure_filename(file.filename)

        # Unique file name (prevents overwrite)
        unique_name = str(uuid.uuid4()) + ".pdf"
        filepath = os.path.join(UPLOAD_FOLDER, unique_name)
        file.save(filepath)

        # -------- READ PDF --------
        text = ""
        try:
            with pdfplumber.open(filepath) as pdf:
                for page in pdf.pages:
                    if page.extract_text():
                        text += page.extract_text()
        except:
            continue

        # CLEAN TEXT
        text = text.replace("|", " ")
        text = text.replace("•", " ")
        text = text.replace("\t", " ")
        text = re.sub(r' +', ' ', text)

        # -------- AI EXTRACTION --------
        name = extract_name(text)
        email = extract_email(text)

        # important content for AI matching
        important_text = text[:2000]

        semantic_score = calculate_similarity(important_text, job_description)
        skills_score = skill_match_score(text, job_description)

        # HYBRID AI SCORING
        score = (0.7 * semantic_score) + (0.3 * skills_score)
        score = round(score, 2)

        results.append([name, email, score])

    # -------- CREATE TABLE --------
    df = pd.DataFrame(results, columns=["Name","Email","Match %"])
    df = df.sort_values(by="Match %", ascending=False)

    candidates = df.to_dict(orient="records")
    return render_template("results.html", candidates=candidates)


if __name__ == "__main__":
    app.run(debug=True)