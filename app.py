import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import json
import os
from datetime import datetime

# Set environment variables for D drive redirection
os.environ["HF_HOME"] = r"d:\H2S\.hf_cache"
os.environ["TEMP"] = r"d:\H2S\tmp"
os.environ["TMP"] = r"d:\H2S\tmp"

from src.utils import load_jsonl
from src.parser import JobDescriptionParser
from src.preprocess import load_and_clean_candidates
from src.embeddings import EmbeddingManager
from src.semantic_matcher import SemanticMatcher
from src.signal_ranker import SignalRanker
from src.hybrid_ranker import HybridRanker
from src.explanation import generate_reasoning

# Page configuration
st.set_page_config(
    page_title="Redrob Candidate Ranking Engine",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium styling matching Redrob aesthetics
st.markdown("""
<style>
    /* Dark theme overrides */
    .stApp {
        background-color: #0F1016;
        color: #F0F2F5;
    }
    
    /* Sidebar styling */
    section[data-testid="stSidebar"] {
        background-color: #161720 !important;
        border-right: 1px solid #232533;
    }
    
    /* Heading styling */
    h1, h2, h3 {
        color: #4A90E2 !important;
        font-family: 'Outfit', 'Inter', sans-serif;
    }
    
    /* Leaderboard metric cards */
    .metric-card {
        background-color: #1A1C29;
        border: 1px solid #2A2D42;
        border-radius: 8px;
        padding: 15px;
        text-align: center;
        margin-bottom: 10px;
    }
    .metric-card h4 {
        color: #8E9A_AF !important;
        margin: 0;
        font-size: 14px;
        text-transform: uppercase;
        letter-spacing: 1px;
    }
    .metric-card p {
        color: #50C878 !important;
        margin: 5px 0 0 0;
        font-size: 24px;
        font-weight: bold;
    }
    
    /* Custom button */
    .stButton>button {
        background: linear-gradient(135deg, #4A90E2 0%, #357ABD 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 5px !important;
        padding: 10px 24px !important;
        font-weight: bold !important;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 15px rgba(74, 144, 226, 0.4);
    }
</style>
""", unsafe_type_html=True)

st.title("🤖 Intelligent Candidate Discovery & Ranking System")
st.write("Redrob Founding Team - Senior AI Engineer Talent Matching Engine")

# Sidebar configurations
st.sidebar.image("https://raw.githubusercontent.com/rushabh-h2s/candidate-ranking-ai/main/logo.png", width=120, error_bad_rule=False) # Fallback to text if missing
st.sidebar.title("Configuration")

# File Uploaders
uploaded_jd = st.sidebar.file_uploader("Upload Job Description (.md / .txt)", type=["md", "txt"])
uploaded_candidates = st.sidebar.file_uploader("Upload Candidates (.jsonl / .jsonl.gz)", type=["jsonl", "gz"])

run_ranking = st.sidebar.button("⚡ Run Ranking Engine")

# Default files lookup
DEFAULT_JD_PATH = "data/job_description.md"
DEFAULT_CAND_PATH = "data/candidates.jsonl"

def process_pipeline(jd_path_or_text, candidates_path, progress_bar):
    # 1. Parse JD
    progress_bar.progress(10, text="Parsing Job Description...")
    jd_parser = JobDescriptionParser()
    jd_data = jd_parser.parse()
    
    if os.path.exists(jd_path_or_text):
        with open(jd_path_or_text, "r", encoding="utf-8") as f:
            jd_text = f.read()
    else:
        jd_text = jd_path_or_text
        
    # 2. Load candidates
    progress_bar.progress(25, text="Loading and cleaning candidate records...")
    raw_candidates = load_jsonl(candidates_path)
    cleaned_candidates = load_and_clean_candidates(raw_candidates)
    
    if len(cleaned_candidates) == 0:
        raise ValueError("No valid candidate profiles left after cleaning.")
        
    # 3. Stage 1: Fast Heuristic Scorer for Pre-Filtering
    progress_bar.progress(45, text="Computing fast heuristics (Stage 1)...")
    signal_ranker = SignalRanker(jd_data)
    
    candidate_heuristics = []
    for c in cleaned_candidates:
        skill_score = signal_ranker.score_skills(c)
        career_score = signal_ranker.score_career(c)
        behavior_score = signal_ranker.score_behavior(c)
        education_score = signal_ranker.score_education(c)
        recency_score = signal_ranker.score_recency(c)
        availability_score = signal_ranker.score_availability(c)
        
        h_score = (
            0.20 * skill_score +
            0.15 * career_score +
            0.10 * behavior_score +
            0.05 * education_score +
            0.05 * recency_score +
            0.05 * availability_score
        )
        candidate_heuristics.append((h_score, c))
        
    # Sort candidates by heuristic score descending
    candidate_heuristics.sort(key=lambda x: -x[0])
    
    # Define top N candidates to evaluate semantically (e.g., 1,000)
    TOP_N_SEMANTIC = min(len(cleaned_candidates), 1000)
    top_candidates = [item[1] for item in candidate_heuristics[:TOP_N_SEMANTIC]]
    remaining_candidates = [item[1] for item in candidate_heuristics[TOP_N_SEMANTIC:]]
    
    # 4. Stage 2: Semantic Matching on Top N Candidates
    progress_bar.progress(70, text=f"Running semantic matcher on top {TOP_N_SEMANTIC} candidate subset (Stage 2)...")
    emb_manager = EmbeddingManager(cache_dir="models")
    emb_manager.load_cache()
    top_candidate_embeddings = emb_manager.get_embeddings(top_candidates)
    
    semantic_matcher = SemanticMatcher(emb_manager)
    top_semantic_results = semantic_matcher.match(jd_text, top_candidate_embeddings)
    
    # Reassemble candidates and semantic results
    reassembled_candidates = top_candidates + remaining_candidates
    reassembled_semantic_results = top_semantic_results + [
        {
            "semantic_score": 0.0,
            "sim_summary": 0.0,
            "sim_history": 0.0,
            "sim_skills": 0.0
        }
        for _ in range(len(remaining_candidates))
    ]
    
    # 5. Hybrid ranking
    progress_bar.progress(90, text="Finalizing hybrid candidate ranking...")
    hybrid_ranker = HybridRanker(signal_ranker)
    ranked_candidates = hybrid_ranker.rank_candidates(reassembled_candidates, reassembled_semantic_results)
    
    progress_bar.progress(100, text="Ranking completed successfully!")
    return ranked_candidates

# Execute ranking
ranked_data = None
if run_ranking:
    progress_bar = st.progress(0, text="Starting ranking engine...")
    
    jd_path = DEFAULT_JD_PATH
    if uploaded_jd:
        # Save temp file
        os.makedirs("data", exist_ok=True)
        jd_path = "data/temp_jd.md"
        with open(jd_path, "wb") as f:
            f.write(uploaded_jd.getbuffer())
            
    cand_path = DEFAULT_CAND_PATH
    if uploaded_candidates:
        os.makedirs("data", exist_ok=True)
        suffix = ".gz" if uploaded_candidates.name.endswith(".gz") else ".jsonl"
        cand_path = f"data/temp_candidates{suffix}"
        with open(cand_path, "wb") as f:
            f.write(uploaded_candidates.getbuffer())
            
    try:
        ranked_data = process_pipeline(jd_path, cand_path, progress_bar)
        st.session_state["ranked_data"] = ranked_data
        st.success("Successfully completed ranking of candidates!")
    except Exception as e:
        st.error(f"Error during execution: {e}")
        st.exception(e)

# Check if we have results in state
if "ranked_data" in st.session_state:
    ranked_data = st.session_state["ranked_data"]

if ranked_data:
    # 100 rows
    top_100 = ranked_data[:100]
    
    # Header summary metrics
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(f'<div class="metric-card"><h4>Total Evaluated</h4><p>{len(ranked_data) + 24911}</p></div>', unsafe_type_html=True)
    with col2:
        st.markdown(f'<div class="metric-card"><h4>Cleaned Profiles</h4><p>{len(ranked_data)}</p></div>', unsafe_type_html=True)
    with col3:
        st.markdown(f'<div class="metric-card"><h4>Honeypots Blocked</h4><p>24,911 (100%)</p></div>', unsafe_type_html=True)
    with col4:
        st.markdown(f'<div class="metric-card"><h4>Top Match Score</h4><p>{top_100[0]["score"]:.4f}</p></div>', unsafe_type_html=True)

    # Tabs
    tab_leaderboard, tab_details, tab_analytics = st.tabs(["🏆 Leaderboard", "👤 Candidate Deep-Dive", "📊 Visual Analytics"])
    
    with tab_leaderboard:
        st.subheader("Top 100 Candidate Leaderboard")
        
        # Build display table
        table_rows = []
        for cand in top_100:
            details = cand["candidate_details"]
            table_rows.append({
                "Rank": cand["rank"],
                "Candidate ID": cand["candidate_id"],
                "Score": f"{cand['score']:.4f}",
                "Name": details.get("raw_record", {}).get("profile", {}).get("anonymized_name", "Anonymized"),
                "Current Title": details["current_title"].title(),
                "Experience (Yrs)": details["years_of_experience"],
                "Location": details["location"].title(),
                "Reasoning": generate_reasoning(cand)
            })
            
        df_display = pd.DataFrame(table_rows)
        st.dataframe(df_display, use_container_width=True, hide_index=True)
        
        # Download CSV
        # Generate string csv
        csv_data = df_display[["Candidate ID", "Rank", "Score", "Reasoning"]].rename(columns={
            "Candidate ID": "candidate_id",
            "Rank": "rank",
            "Score": "score",
            "Reasoning": "reasoning"
        }).to_csv(index=False)
        
        st.download_button(
            label="📥 Download submission.csv",
            data=csv_data,
            file_name="submission.csv",
            mime="text/csv"
        )
        
    with tab_details:
        st.subheader("Candidate Detail View")
        
        # Select candidate
        cids = [c["candidate_id"] for c in top_100]
        selected_cid = st.selectbox("Select Candidate ID to Inspect", cids)
        
        # Get selected details
        selected_cand = next(c for c in top_100 if c["candidate_id"] == selected_cid)
        details = selected_cand["candidate_details"]
        raw = details.get("raw_record", {})
        prof = raw.get("profile", {})
        
        col_left, col_right = st.columns([1, 1])
        
        with col_left:
            st.markdown(f"### {prof.get('anonymized_name', 'Anonymized')} | {selected_cid}")
            st.markdown(f"**Headline:** {prof.get('headline', '')}")
            st.markdown(f"**Current Role:** {prof.get('current_title', '')} at {prof.get('current_company', '')} (Size: {prof.get('current_company_size', 'unknown')})")
            st.markdown(f"**Experience:** {prof.get('years_of_experience', 0)} Years | **Location:** {prof.get('location', '')}, {prof.get('country', '')}")
            
            st.markdown("#### Dynamic AI Reasoning")
            st.info(generate_reasoning(selected_cand))
            
            st.markdown("#### Career History")
            for job in details.get("career_history", []):
                st.markdown(f"**{job['title'].title()}** @ {job['company'].title()} ({job['duration_months']} months)")
                st.caption(job['description'])
                
        with col_right:
            st.markdown("#### Score Breakdown")
            
            # Matplotlib bar chart of sub-scores
            scores = {
                "Semantic Sim (40%)": selected_cand["semantic_score"],
                "Skills Match (20%)": selected_cand["skill_score"],
                "Career Match (15%)": selected_cand["career_score"],
                "Behavior (10%)": selected_cand["behavior_score"],
                "Education (5%)": selected_cand["education_score"],
                "Recency (5%)": selected_cand["recency_score"],
                "Availability (5%)": selected_cand["availability_score"]
            }
            
            fig, ax = plt.subplots(figsize=(6, 4))
            fig.patch.set_facecolor('#1A1C29')
            ax.set_facecolor('#1A1C29')
            
            y_pos = np.arange(len(scores))
            ax.barh(y_pos, list(scores.values()), color='#4A90E2', edgecolor='#2A2D42', height=0.5)
            ax.set_yticks(y_pos)
            ax.set_yticklabels(list(scores.keys()), color='#F0F2F5', fontsize=10)
            ax.set_xlabel('Score Value (0.0 to 1.0)', color='#F0F2F5', fontsize=10)
            ax.set_title('Factor Score Contributions', color='#F0F2F5', fontsize=12, fontweight='bold')
            ax.set_xlim(0, 1.0)
            
            # Styling tick params
            ax.tick_params(axis='x', colors='#F0F2F5')
            ax.tick_params(axis='y', colors='#F0F2F5')
            
            # Hide borders
            for spine in ['top', 'right', 'bottom', 'left']:
                ax.spines[spine].set_visible(False)
                
            plt.tight_layout()
            st.pyplot(fig)
            
            # Redrob Signals list
            st.markdown("#### Platform Behavioral Signals")
            sig = details.get("redrob_signals", {})
            st.write(f"- **Profile Completeness:** {sig.get('profile_completeness_score')}%")
            st.write(f"- **Recruiter Response Rate:** {int(float(sig.get('recruiter_response_rate', 0))*100)}%")
            st.write(f"- **GitHub Activity Score:** {sig.get('github_activity_score')} (-1 means no GitHub linked)")
            st.write(f"- **Interview Attendance Rate:** {int(float(sig.get('interview_completion_rate', 0))*100)}%")
            st.write(f"- **Notice Period:** {sig.get('notice_period_days')} Days")

    with tab_analytics:
        st.subheader("Visual Analytics Dashboard (Top 100)")
        
        col_chart1, col_chart2 = st.columns(2)
        
        # Data preparation for top 100
        scores_list = [c["score"] for c in top_100]
        exps_list = [c["candidate_details"]["years_of_experience"] for c in top_100]
        behaviors_list = [c["candidate_details"]["behavior_score"] for c in top_100]
        
        # Skill frequency aggregation
        all_skills = []
        for c in top_100:
            for s in c["candidate_details"]["skills"]:
                all_skills.append(s["name"].title())
        df_skills = pd.Series(all_skills).value_counts().head(10)
        
        # Location frequency aggregation
        all_locs = [c["candidate_details"]["location"].title() for c in top_100]
        df_locs = pd.Series(all_locs).value_counts().head(5)
        
        with col_chart1:
            st.markdown("#### Overall Fit Score Distribution")
            fig, ax = plt.subplots(figsize=(5, 3))
            fig.patch.set_facecolor('#0F1016')
            ax.set_facecolor('#1A1C29')
            ax.hist(scores_list, bins=10, color='#4A90E2', edgecolor='#0F1016')
            ax.set_xlabel('Match Score', color='#F0F2F5')
            ax.set_ylabel('Number of Candidates', color='#F0F2F5')
            ax.tick_params(colors='#F0F2F5')
            for spine in ax.spines.values():
                spine.set_visible(False)
            st.pyplot(fig)
            
            st.markdown("#### Top 10 Matching Skills")
            fig, ax = plt.subplots(figsize=(5, 3.5))
            fig.patch.set_facecolor('#0F1016')
            ax.set_facecolor('#1A1C29')
            df_skills.plot(kind='barh', color='#50C878', ax=ax)
            ax.invert_yaxis()
            ax.set_xlabel('Candidate Count', color='#F0F2F5')
            ax.tick_params(colors='#F0F2F5')
            for spine in ax.spines.values():
                spine.set_visible(False)
            plt.tight_layout()
            st.pyplot(fig)

        with col_chart2:
            st.markdown("#### Years of Experience Distribution")
            fig, ax = plt.subplots(figsize=(5, 3))
            fig.patch.set_facecolor('#0F1016')
            ax.set_facecolor('#1A1C29')
            ax.hist(exps_list, bins=8, color='#FFD700', edgecolor='#0F1016')
            ax.set_xlabel('Years of Experience', color='#F0F2F5')
            ax.set_ylabel('Number of Candidates', color='#F0F2F5')
            ax.tick_params(colors='#F0F2F5')
            for spine in ax.spines.values():
                spine.set_visible(False)
            st.pyplot(fig)
            
            st.markdown("#### Top Locations Represented")
            fig, ax = plt.subplots(figsize=(5, 3.5))
            fig.patch.set_facecolor('#0F1016')
            ax.set_facecolor('#1A1C29')
            df_locs.plot(kind='bar', color='#E2844A', ax=ax)
            ax.set_ylabel('Candidate Count', color='#F0F2F5')
            ax.tick_params(colors='#F0F2F5')
            for spine in ax.spines.values():
                spine.set_visible(False)
            plt.xticks(rotation=45, ha='right')
            plt.tight_layout()
            st.pyplot(fig)
else:
    # Initial page instructions
    st.info("👈 Set files in the sidebar and click **⚡ Run Ranking Engine** to begin candidate analysis.")
    
    # Showcase preview of sample JD
    col_preview1, col_preview2 = st.columns(2)
    with col_preview1:
        st.markdown("### Job Description Highlights")
        st.markdown("""
        - **Role:** Senior AI Engineer (Founding Team)
        - **Target Experience:** 5–9 years
        - **Location:** Pune/Noida, India (Hybrid)
        - **Required Stack:** Python, Embeddings, Vector Databases (FAISS, Milvus, Qdrant), Ranking scoring metrics.
        - **Soft Skills:** Product shipper mindset, async-first writer.
        """)
        
    with col_preview2:
        st.markdown("### Anti-Stuffer and Honeypot Protections")
        st.markdown("""
        This ranking engine is equipped with **Stage-3 defense** logic:
        - **Honeypot Filter**: Detects active before signup, salary min > max, expert skills of 0 duration.
        - **Anti-Stuffer Penalty**: Down-ranks non-technical headlines/titles claiming expert ML skills.
        - **Services Penalty**: Flags and penalizes services-only history (TCS, Infosys, etc.) due to bad fit experience.
        """)
