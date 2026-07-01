import numpy as np
from src.utils import get_logger

logger = get_logger("semantic_matcher")

def cosine_similarity(v1, v2):
    """Computes cosine similarity between two vectors."""
    norm1 = np.linalg.norm(v1)
    norm2 = np.linalg.norm(v2)
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return float(np.dot(v1, v2) / (norm1 * norm2))

class SemanticMatcher:
    def __init__(self, embedding_manager):
        self.embedding_manager = embedding_manager
        
    def match(self, jd_text, candidates_emb):
        """
        Computes semantic similarity scores for a list of candidate embeddings.
        - jd_text: raw text of the job description
        - candidates_emb: list of dicts containing cached candidate embeddings
        """
        logger.info("Computing semantic similarity scores...")
        
        # 1. Generate Job Description Embedding
        jd_emb = self.embedding_manager.get_text_embedding(jd_text)
        
        # 2. Compute similarity for each candidate
        semantic_scores = []
        for emb in candidates_emb:
            # Cosine similarity for each profile section
            sim_summary = cosine_similarity(jd_emb, emb["summary"])
            sim_history = cosine_similarity(jd_emb, emb["history"])
            sim_skills = cosine_similarity(jd_emb, emb["skills"])
            
            # Combine similarities
            # Summary represents overall profile, history shows depth of experience, skills list shows matching stack
            combined_sim = (0.5 * sim_summary) + (0.3 * sim_history) + (0.2 * sim_skills)
            
            # Bound between 0 and 1
            combined_sim = max(0.0, min(1.0, combined_sim))
            
            semantic_scores.append({
                "semantic_score": combined_sim,
                "sim_summary": sim_summary,
                "sim_history": sim_history,
                "sim_skills": sim_skills
            })
            
        logger.info(f"Computed semantic similarity for {len(candidates_emb)} profiles.")
        return semantic_scores
