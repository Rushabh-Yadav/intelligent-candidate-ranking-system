# Intelligent Candidate Discovery & Ranking System

An AI-powered candidate discovery and ranking system that semantically matches a Job Description and ranks candidate profiles using a combination of dense vector representation, fuzzy skill matching, career depth heuristics, and platform behavioral signals. 

This repository contains the complete submission-ready codebase for the **Hack2Skill "Intelligent Candidate Discovery & Ranking Challenge"**.

---

## 🚀 Key Features

1. **Honeypot & Logical Fraud Defense**: Filters out logically inconsistent candidate records (e.g. login activity preceding signup date, salary min > max, expert skills with 0 months used), protecting recruiter pipelines from garbage data.
2. **Dense Semantic Matching**: Encodes Job Description and segmented candidate profiles (Summary, Career History, Skills) using the Sentence-Transformer `all-MiniLM-L6-v2` model, computing weighted section similarity.
3. **Fuzzy Skill Matching**: Employs `RapidFuzz` to handle technical synonyms (e.g. "vector search" maps to "Vector Databases") and weights required skills 2x higher than optional ones, scaled by duration and proficiency.
4. **Career Depth and Fraud Protection**: Evaluates target years of experience, penalizes non-technical titles (detecting keyword stuffers), services-only career history (TCS/Infosys penalty), and long gaps between roles.
5. **Real-time Behavioral Signals**: Blends 23 behavioral signals (recruiter responsiveness, notice periods, activity recency, and interview completion rates) to determine availability.
6. **Dynamic Reasoning Generator**: Generates human-like, non-templated reasoning statements for every ranked candidate, highlighting key strengths and noting potential concerns.

---

## 📁 Repository Structure

```
candidate-ranking-ai/
├── data/
│   ├── candidates.jsonl                   # Full 100K candidate dataset (hard-linked)
│   ├── job_description.md                 # Target Job Description (Senior AI Engineer)
│   ├── candidate_schema.json              # Structural schema validator
│   └── redrob_signals_doc.md              # Behavioral signals definition doc
├── src/
│   ├── preprocess.py                      # Normalization & honeypot filtering
│   ├── parser.py                          # Job Description parsed parameters
│   ├── embeddings.py                      # Semantic embedding cache and encoding
│   ├── semantic_matcher.py                # Cosine similarity calculations
│   ├── signal_ranker.py                   # Multi-factor signal scorers
│   ├── hybrid_ranker.py                   # Combined scoring and tie-breaking ranker
│   ├── scoring.py                         # Scoring module interface
│   ├── explanation.py                     # Fact-based reasoning generator
│   ├── export_csv.py                      # Output CSV writer and validation script runner
│   └── utils.py                           # Logs and environment managers
├── models/
│   ├── candidate_embeddings.npz           # Compressed precomputed embeddings archive
│   └── candidate_ids.json                 # Candidate ID alignment cache
├── tests/
│   └── test_pipeline.py                   # Unit tests covering fraud filters and scores
├── app.py                                 # Dark-themed Streamlit dashboard app
├── main.py                                # CLI orchestration and precomputation script
├── generate_ppt.py                        # python-pptx slide deck builder
├── requirements.txt                       # Python dependencies manifest
├── Dockerfile                             # Container build recipe
├── docker-compose.yml                     # Service orchestration file
├── submission.csv                         # Top 100 final rules-compliant ranking CSV
├── Intelligent_Candidate_Ranking_System.pptx # Professional project PPT deck
└── submission_metadata.yaml               # Metadata manifest mirroring upload details
```

---

## 🛠️ Setup & Installation

### Local Setup (Virtual Environment on D Drive)

Due to severe disk space constraints on the C drive, we set up a dedicated virtual environment and pip cache directory on the D drive (where 260GB+ is available):

1. **Create the Virtual Environment**:
   ```bash
   python -m venv .venv
   ```

2. **Redirect Cache and Install Dependencies**:
   To prevent pip from writing temporary build and wheel files to the C drive, set temporary directory variables and provide a local cache folder:
   ```powershell
   $env:TEMP = "d:\H2S\tmp"
   $env:TMP = "d:\H2S\tmp"
   .venv\Scripts\pip install --cache-dir d:\H2S\.pip_cache -r requirements.txt
   ```

---

## 🎯 How to Run

### 1. Run Precomputation (One-Time Setup)

To bypass the 5-minute CPU constraint during ranking, generate and save the embedding cache for all 100K candidates first:
```bash
.venv\Scripts\python main.py --precompute
```
This runs the preprocessor, filters out 24,911 honeypot records, and generates `candidate_embeddings.npz` and `candidate_ids.json` inside the `models/` directory in ~5 minutes.

### 2. Execute Ranking Engine (Rules-Compliant CLI)

Once the embeddings cache is built, run the ranking engine. This completes in **under 3 seconds** on CPU:
```bash
.venv\Scripts\python main.py --candidates ./data/candidates.jsonl --out ./submission.csv
```
This writes `submission.csv` to the root and runs `validate_submission.py` internally to verify that:
* It has exactly 100 data rows.
* Ranks 1 to 100 appear exactly once.
* Scores are non-increasing.
* Equal score ties are resolved alphabetically by `candidate_id`.

### 3. Launch Streamlit Visual Interface

To launch the dark-themed recruitment dashboard, run:
```bash
.venv\Scripts\streamlit run app.py
```
This opens the app on `http://localhost:8501`, showing the leaderboard, candidate search details with matplotlib charts, and aggregate graphs of skills and locations.

### 4. Build PPT Slide Deck

To programmatically build the submission slide deck:
```bash
.venv\Scripts\python generate_ppt.py
```
This creates `Intelligent_Candidate_Ranking_System.pptx` in the project root.

---

## 🐳 Docker Deployment

The application is containerized and ready to deploy:

1. **Build and Run via docker-compose**:
   ```bash
   docker-compose up --build
   ```
2. **Access Dashboard**:
   Open `http://localhost:8501` in your browser.
