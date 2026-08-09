# AI Smart Civic Services

**Batch: Advanced AI & Data Science** — Problem-Solving Hackathon

A working platform where citizens report local civic problems (broken streetlights,
potholes, water leaks, garbage overflow, etc.) and an AI pipeline automatically
classifies, prioritizes, and summarizes each complaint for the service team —
turning unstructured text into structured, actionable data.

---

## 1. The Problem

Citizens report local infrastructure issues through fragmented, informal channels.
Service teams then have to manually read every complaint to figure out **what** it
is about, **how urgent** it is, and **which department** should handle it. That's
slow and inconsistent. This project automates that triage step with AI, while
keeping a human administrator in full control of the workflow.

## 2. Features

| Feature | Description |
|---|---|
| Citizen complaint form | Submit description + location, get instant AI feedback |
| **AI category classification** | Predicts Road / Water / Waste / Electricity / Drainage / Safety / Other |
| **AI priority prediction** | Predicts Low / Medium / High / Critical urgency |
| **AI extractive summarization** | Produces a short, actionable summary for the service team |
| Auto department routing | Category → responsible department mapping |
| Admin dashboard | View, search, filter, and update complaints |
| Analytics | Category/priority/status distributions, resolution-time stats, 7-day trend, charts |
| Error handling | Empty input, invalid status, AI failure fallback, DB errors |

This satisfies the "at least two AI capabilities" requirement for the Advanced
batch with **three** genuine, trained/algorithmic AI features (not just one
LLM sentence).

## 3. AI Technology — What It Receives, Does, Returns, and Its Limits

All AI logic lives in `models/ai_analyzer.py`, in the `AIAnalyzer` class.

### 3.1 Category classifier
- **Type:** TF-IDF (unigram+bigram) vectorizer → Logistic Regression (scikit-learn)
- **Receives:** Raw complaint text
- **Returns:** One of 7 categories + confidence score
- **Trained on:** `ai/data/training_data.csv` — 630 synthetically generated,
  templated-but-varied labeled examples (see `ai/generate_dataset.py`)

### 3.2 Priority classifier
- **Type:** Independent TF-IDF → Logistic Regression pipeline, same architecture,
  different label (Low/Medium/High/Critical)
- **Receives:** Raw complaint text
- **Returns:** Priority level + confidence score

### 3.3 AI summarizer
- **Type:** Unsupervised extractive summarization (TextRank-lite): each sentence
  is vectorized with TF-IDF, scored by its cosine-similarity centrality against
  every other sentence in the complaint, and the top-scoring sentence(s) are kept
  and lightly cleaned of filler phrases ("there is...", "I want to report that...").
  For very short complaints it falls back to filler-trimming only.
- **Receives:** Raw complaint text
- **Returns:** A 1–2 sentence actionable summary, built entirely from the
  citizen's own words (never invents facts)

### 3.4 Why this approach for a hackathon
No external API key is required (nothing to leak, nothing that can silently
fail from network/rate-limit issues at demo time), it runs fully offline and
deterministically, and it lets us show real training code, real evaluation
metrics, and real model files — which is what "genuine AI feature" and
"explainability" mean in the rubric.

### 3.5 Limitations (see also `ai/testing_evidence.md`)
- The training data is **synthetic and templated**. Held-out accuracy on that
  same distribution is ~100%, which is expected and *not* representative of
  real-world accuracy — it mainly proves the pipeline is correctly wired up.
  We tested the models on **freeform sentences we wrote by hand**, not from
  the templates, to get an honest read on generalization (see testing evidence).
- Priority prediction is a proxy for *urgency language* in the text, not a
  verified on-the-ground severity assessment. High/Critical predictions should
  still be reviewed by a human before action is taken.
- The summarizer is extractive, not generative — it trims and selects real
  sentences rather than paraphrasing fluently like an LLM would.
- Single-issue focus: a complaint describing two unrelated problems will only
  get one category.

## 4. System Architecture

```
Citizen / Admin Web UI  (static/citizen.html, static/admin.html)
        │  HTTP (fetch)
        ▼
Flask API  (app.py)
        │
        ▼
ComplaintManager  (models/complaint_manager.py)   ← orchestration / business logic
        │                    │                 │
        ▼                    ▼                 ▼
  AIAnalyzer          DatabaseManager     NotificationManager
  (models/ai_analyzer)  (models/database_manager, SQLite)   (models/notification_manager)
        │
        ▼
  category_pipeline.pkl / priority_pipeline.pkl   (trained scikit-learn models)
```

Reference flow: **Citizen/Admin UI → Flask API → ComplaintManager → AIAnalyzer →
DatabaseManager → Admin Dashboard**

### OOP design
| Class | Responsibility |
|---|---|
| `Complaint` | Data entity + validation of status transitions |
| `AIAnalyzer` | All AI operations (classification, priority, summarization) |
| `ComplaintManager` | Orchestrates AI + DB + notifications; computes statistics |
| `DatabaseManager` | Owns all SQLite access |
| `NotificationManager` | Logs/alerts on new + critical + status-changed complaints |

## 5. Data Model

`complaints` table (SQLite): `complaint_id, description, location, category,
priority, status, assigned_department, ai_summary, ai_confidence, date,
citizen_name, resolved_date`

## 6. Setup & Usage (Local)

```bash
cd civic_ai
pip install -r requirements.txt

# (Optional) regenerate data / retrain models — already included as .pkl files
python3 ai/generate_dataset.py
python3 ai/train_model.py

# Run the app
python3 app.py
```

Then open:
- `http://localhost:5000/` — citizen complaint form
- `http://localhost:5000/admin` — admin dashboard

## 7. Deployment

The app is a standard Flask app with a `Procfile` (`web: gunicorn app:app`),
ready for **Render**, **Railway**, or **PythonAnywhere**:

1. Push this folder to a GitHub repo.
2. On Render/Railway: "New Web Service" → connect the repo.
   - Build command: `pip install -r requirements.txt`
   - Start command: `gunicorn app:app --bind 0.0.0.0:$PORT`
3. No environment variables/API keys are required — the AI runs locally in-process.
4. The SQLite file is created automatically on first request.

> Note: free-tier hosts often use an ephemeral filesystem, so the SQLite DB may
> reset on redeploy. For a persistent production setup, swap `DatabaseManager`
> to a hosted Postgres DB — the rest of the app doesn't need to change since
> all DB access goes through that one class.

## 8. Statistics / Analytics (`GET /api/stats`)

- Category & priority & status & department distributions (frequency counts)
- Resolution-time statistics: mean, median, min, max, standard deviation
  (via Python's `statistics` module) over resolved complaints
- 7-day submission trend
- All rendered as charts (Chart.js) on the admin dashboard, with the raw
  numbers explained, not just displayed

## 9. Security & Responsible Data Use

- No API keys are used anywhere in this project (fully offline AI), so there's
  nothing to leak in the GitHub repo.
- Training data is synthetic (self-generated), not scraped from any
  restricted source.

## 10. Project Structure

```
civic_ai/
├── app.py                     # Flask API + routes
├── requirements.txt
├── Procfile
├── models/
│   ├── complaint.py            # Complaint entity
│   ├── ai_analyzer.py          # AIAnalyzer (the AI service class)
│   ├── complaint_manager.py    # Orchestration + statistics
│   ├── database_manager.py     # SQLite persistence
│   └── notification_manager.py # Alerts/logging
├── ai/
│   ├── generate_dataset.py     # Synthetic dataset generator
│   ├── train_model.py          # Trains + saves both classifiers
│   ├── data/training_data.csv  # 630 labeled examples
│   ├── saved/*.pkl             # Trained models (already trained)
│   └── testing_evidence.md     # Honest AI test results
└── static/
    ├── citizen.html / admin.html
    ├── style.css / app.js / admin.js
```
