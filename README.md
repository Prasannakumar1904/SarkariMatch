# SarkariMatch — Multi-Agent ML/DL Resume-to-Government-Job Matcher

Upload a resume (PDF) and get it analyzed by a **4-agent Machine Learning /
Deep Learning pipeline**, then matched against real government exam
categories (GATE, SSC, TNPSC, IBPS, Railways, ISRO, DRDO), each with a
direct link to the correct official portal. Optional face-based login
verification is included as a genuine biometric identity check.

**No API key, subscription, or internet call is required for any AI
agent** — everything runs locally using `scikit-learn` and `OpenCV`.

## The agent pipeline

```
Resume PDF
    │
    ▼
Agent 1 — NLP Extraction Agent (Machine Learning: TF-IDF + cosine similarity)
    → detects skills & engineering branch
    │
    ▼
Agent 2 — Neural Year Classifier Agent (Deep Learning: multi-layer neural network)
    → classifies year-of-study status
    │
    ▼
Agent 3 — ML Job Matching Agent (Machine Learning: TF-IDF + cosine similarity)
    → ranks and scores government job matches
```

```
Agent 4 — Face Verification Agent (Machine Learning: OpenCV LBPH face recognition)
    → confirms a login photo matches the photo a user enrolled with
```

`ai/pipeline.py` (`ResumeToJobsPipeline`) coordinates agents 1–3. Agent 4
(`ai/face_verification_agent.py`) is used directly by `app.py` in the
registration and login flow.

**On the face-verification feature — scope, by design:** this agent only
ever answers "does this face match the one this account registered with."
It does **not** infer gender, age, or any other attribute from a face —
that kind of demographic inference from appearance is unreliable and was
deliberately left out. Enrollment and verification are both optional;
skipping either never blocks access to the app.

**On "login to apply" for government portals:** this app does not and
cannot log into government portals on your behalf — no third-party tool
legitimately can, since TNPSC/SSC/IBPS/UPSC etc. don't allow external
login integration for security reasons. Every "Go to official site"
button sends you to the real, correct government page, and you apply
there directly with your own credentials.

## Project structure

```
app.py                             Flask app: routes for auth, upload, dashboard, face verification
ai/nlp_extraction_agent.py          Agent 1 (ML) — skill/branch detection
ai/neural_classifier_agent.py       Agent 2 (DL) — year-status neural network
ai/ml_matching_agent.py             Agent 3 (ML) — job ranking via similarity
ai/face_verification_agent.py       Agent 4 (ML) — face identity verification
ai/pipeline.py                       Orchestrates agents 1–3
parser/resume_parser.py             PDF text extraction + regex contact info
dataset/govt_jobs.json              Curated government job categories + links
database/db.py                       SQLAlchemy User model (auth + gender + face encoding + saved matches)
templates/                           Jinja templates (home, login, register, dashboard, face pages)
templates/_face_capture.html         Reusable camera/upload widget (shared across pages)
static/style.css                     Design system (Fraunces + IBM Plex type, navy/gold civic palette)
```

## Setup

```powershell
py -m venv venv
venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
py app.py
```

Then open http://127.0.0.1:5000

## Checking the agents are running

Visit http://127.0.0.1:5000/agent-status — lists all four agents.

## The gender field — what it's actually for

Registration includes an optional, self-reported gender field. It is
**never used for authentication or access control** — it only surfaces a
general note on job listings that many government exams have gender-based
age/fee relaxations, and points people to the official notification for
exact figures. This deliberately avoids inferring gender from a photo,
which is unreliable and can misgender real users.

## Extending

- Add more jobs: edit `dataset/govt_jobs.json` — no code changes needed.
- Tune face-match strictness: `CONFIDENCE_THRESHOLD` in
  `ai/face_verification_agent.py` (lower = stricter).
- Add password reset / email verification for production use.
- Swap SQLite for Postgres before deploying anywhere public.
