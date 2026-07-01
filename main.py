import os
import argparse
import sys
from src.utils import get_logger, load_jsonl
from src.parser import JobDescriptionParser
from src.preprocess import load_and_clean_candidates
from src.embeddings import EmbeddingManager
from src.semantic_matcher import SemanticMatcher
from src.signal_ranker import SignalRanker
from src.hybrid_ranker import HybridRanker
from src.export_csv import export_top_100_to_csv

logger = get_logger("main")

def main():
    parser = argparse.ArgumentParser(description="Intelligent Candidate Discovery & Ranking Engine")
    parser.add_argument("--candidates", type=str, default="data/candidates.jsonl", help="Path to candidates jsonl dataset")
    parser.add_argument("--jd", type=str, default="data/job_description.md", help="Path to job description md file")
    parser.add_argument("--out", type=str, default="submission.csv", help="Path to output submission CSV")
    parser.add_argument("--precompute", action="store_true", help="Precompute embeddings for all candidates and exit")
    
    args = parser.parse_args()
    
    # 1. Load job description
    logger.info("Initializing Job Description parser...")
    jd_parser = JobDescriptionParser(args.jd)
    jd_data = jd_parser.parse()
    
    # Load raw JD text for semantic matching
    jd_text = ""
    if os.path.exists(args.jd):
        with open(args.jd, "r", encoding="utf-8") as f:
            jd_text = f.read()
    else:
        logger.error(f"Job Description file not found: {args.jd}")
        sys.exit(1)
        
    # 2. Load and preprocess candidate records
    logger.info("Loading candidates dataset...")
    raw_candidates = load_jsonl(args.candidates)
    
    # Clean and preprocess (filters honeypots and duplicates)
    cleaned_candidates = load_and_clean_candidates(raw_candidates)
    
    if len(cleaned_candidates) == 0:
        logger.error("No valid candidate profiles left after cleaning.")
        sys.exit(1)
        
    # 3. Setup Embedding Manager
    emb_manager = EmbeddingManager(cache_dir="models")
    
    # If the user explicitly wants to precompute everything (offline setup)
    if args.precompute:
        logger.info("Starting embeddings precomputation pipeline...")
        # Get embeddings (which will generate them and populate the cache)
        emb_manager.get_embeddings(cleaned_candidates)
        # Save cache to disk
        emb_manager.save_cache()
        logger.info("Embeddings precomputation complete. Cache saved.")
        sys.exit(0)

    # 4. Two-Stage Retrieval Optimization
    # To run CPU ranking in under 2 minutes completely on the fly:
    # First, calculate heuristic scores (skills, career, behavior, edu, availability, recency).
    # Then, run the SentenceTransformer only on the top 2,500 candidates.
    logger.info("Stage 1: Computing fast heuristic scores for all candidates...")
    signal_ranker = SignalRanker(jd_data)
    
    candidate_heuristics = []
    for c in cleaned_candidates:
        skill_score = signal_ranker.score_skills(c)
        career_score = signal_ranker.score_career(c)
        behavior_score = signal_ranker.score_behavior(c)
        education_score = signal_ranker.score_education(c)
        recency_score = signal_ranker.score_recency(c)
        availability_score = signal_ranker.score_availability(c)
        
        # Cache the calculated scores on the candidate dict to prevent slow recalculation in HybridRanker
        c["skill_score"] = skill_score
        c["career_score"] = career_score
        c["behavior_score"] = behavior_score
        c["education_score"] = education_score
        c["recency_score"] = recency_score
        c["availability_score"] = availability_score
        
        # Heuristic sum (weight = 0.60)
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
    
    # Define top N candidates to evaluate semantically
    TOP_N_SEMANTIC = min(len(cleaned_candidates), 1000)
    logger.info(f"Selecting Top {TOP_N_SEMANTIC} candidates by heuristic score for semantic evaluation...")
    
    top_candidates = [item[1] for item in candidate_heuristics[:TOP_N_SEMANTIC]]
    remaining_candidates = [item[1] for item in candidate_heuristics[TOP_N_SEMANTIC:]]
    
    # 5. Semantic Matching on Top N Candidates
    logger.info("Stage 2: Running semantic matcher on selected candidate subset...")
    top_candidate_embeddings = emb_manager.get_embeddings(top_candidates)
    
    semantic_matcher = SemanticMatcher(emb_manager)
    top_semantic_results = semantic_matcher.match(jd_text, top_candidate_embeddings)
    
    # Reassemble candidates and semantic results in unified order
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
    
    # 6. Hybrid ranking
    hybrid_ranker = HybridRanker(signal_ranker)
    ranked_candidates = hybrid_ranker.rank_candidates(reassembled_candidates, reassembled_semantic_results)
    
    # 7. Export and validate
    success = export_top_100_to_csv(ranked_candidates, args.out)
    
    if success:
        st_out = f"submission.csv successfully generated and validated. Top candidate score: {ranked_candidates[0]['score']:.4f}."
        logger.info(st_out)
    else:
        logger.error("Pipeline executed but CSV validation failed.")
        sys.exit(1)

if __name__ == "__main__":
    main()
