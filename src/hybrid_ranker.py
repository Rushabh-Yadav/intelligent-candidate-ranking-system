from src.utils import get_logger

logger = get_logger("hybrid_ranker")

class HybridRanker:
    def __init__(self, signal_ranker):
        self.signal_ranker = signal_ranker
        
    def rank_candidates(self, cleaned_candidates, semantic_results):
        """
        Combines semantic similarity and secondary scoring dimensions to calculate
        an overall suitability score, then ranks the candidates.
        """
        logger.info(f"Computing hybrid scores for {len(cleaned_candidates)} candidates...")
        
        ranked_candidates = []
        for idx, candidate in enumerate(cleaned_candidates):
            cid = candidate["candidate_id"]
            
            # 1. Retrieve semantic similarities
            sem_res = semantic_results[idx]
            semantic_score = sem_res["semantic_score"]
            
            # 2. Retrieve cached secondary factors if present, otherwise compute on the fly
            skill_score = candidate.get("skill_score")
            if skill_score is None:
                skill_score = self.signal_ranker.score_skills(candidate)
                
            career_score = candidate.get("career_score")
            if career_score is None:
                career_score = self.signal_ranker.score_career(candidate)
                
            behavior_score = candidate.get("behavior_score")
            if behavior_score is None:
                behavior_score = self.signal_ranker.score_behavior(candidate)
                
            education_score = candidate.get("education_score")
            if education_score is None:
                education_score = self.signal_ranker.score_education(candidate)
                
            recency_score = candidate.get("recency_score")
            if recency_score is None:
                recency_score = self.signal_ranker.score_recency(candidate)
                
            availability_score = candidate.get("availability_score")
            if availability_score is None:
                availability_score = self.signal_ranker.score_availability(candidate)
            
            # 3. Hybrid scoring formula
            overall_score = (
                0.40 * semantic_score +
                0.20 * skill_score +
                0.15 * career_score +
                0.10 * behavior_score +
                0.05 * education_score +
                0.05 * recency_score +
                0.05 * availability_score
            )
            
            # Bound and round
            overall_score = round(max(0.0, min(1.0, overall_score)), 5)
            
            ranked_candidates.append({
                "candidate_id": cid,
                "score": overall_score,
                "semantic_score": semantic_score,
                "skill_score": skill_score,
                "career_score": career_score,
                "behavior_score": behavior_score,
                "education_score": education_score,
                "recency_score": recency_score,
                "availability_score": availability_score,
                "candidate_details": candidate
            })
            
        # 4. Sort and Rank candidates
        # Rule: sort by score descending, break ties with candidate_id ascending alphabetical
        logger.info("Sorting candidates and resolving ties...")
        ranked_candidates.sort(key=lambda x: (-x["score"], x["candidate_id"]))
        
        # Assign ranks (1-indexed)
        for rank_idx, cand in enumerate(ranked_candidates):
            cand["rank"] = rank_idx + 1
            
        logger.info("Hybrid ranking complete.")
        return ranked_candidates
