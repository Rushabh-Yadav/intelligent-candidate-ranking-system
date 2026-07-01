import os
import json
import numpy as np
from sentence_transformers import SentenceTransformer
from src.utils import get_logger

logger = get_logger("embeddings")

class EmbeddingManager:
    def __init__(self, cache_dir="models", model_name="all-MiniLM-L6-v2"):
        self.cache_dir = cache_dir
        self.model_name = model_name
        self.model = None
        self.cache = {}  # candidate_id -> {summary_emb, history_emb, skills_emb}
        
    def _lazy_load_model(self):
        """Loads the SentenceTransformer model only when needed to save memory."""
        if self.model is None:
            logger.info(f"Loading SentenceTransformer model '{self.model_name}' (CPU only)...")
            # Force CPU usage
            self.model = SentenceTransformer(self.model_name, device="cpu")
            logger.info("Model loaded successfully.")
            
    def load_cache(self):
        """Loads precomputed embeddings from disk if they exist."""
        emb_path = os.path.join(self.cache_dir, "candidate_embeddings.npz")
        ids_path = os.path.join(self.cache_dir, "candidate_ids.json")
        
        if os.path.exists(emb_path) and os.path.exists(ids_path):
            logger.info("Loading precomputed embeddings cache...")
            try:
                with open(ids_path, "r", encoding="utf-8") as f:
                    candidate_ids = json.load(f)
                
                data = np.load(emb_path)
                summaries = data["summaries"]
                histories = data["histories"]
                skills = data["skills"]
                
                for idx, cid in enumerate(candidate_ids):
                    self.cache[cid] = {
                        "summary": summaries[idx],
                        "history": histories[idx],
                        "skills": skills[idx]
                    }
                logger.info(f"Successfully loaded embeddings cache for {len(candidate_ids)} candidates.")
                return True
            except Exception as e:
                logger.error(f"Failed to load embeddings cache: {e}")
        else:
            logger.warning("No precomputed embeddings cache found.")
        return False

    def save_cache(self):
        """Saves current cache to disk."""
        os.makedirs(self.cache_dir, exist_ok=True)
        emb_path = os.path.join(self.cache_dir, "candidate_embeddings.npz")
        ids_path = os.path.join(self.cache_dir, "candidate_ids.json")
        
        logger.info(f"Saving embeddings cache for {len(self.cache)} candidates...")
        candidate_ids = list(self.cache.keys())
        summaries = np.array([self.cache[cid]["summary"] for cid in candidate_ids])
        histories = np.array([self.cache[cid]["history"] for cid in candidate_ids])
        skills = np.array([self.cache[cid]["skills"] for cid in candidate_ids])
        
        try:
            np.savez_compressed(emb_path, summaries=summaries, histories=histories, skills=skills)
            with open(ids_path, "w", encoding="utf-8") as f:
                json.dump(candidate_ids, f)
            logger.info("Embeddings cache saved successfully.")
        except Exception as e:
            logger.error(f"Failed to save embeddings cache: {e}")

    def get_candidate_text_representations(self, c):
        """Constructs string representations for embedding from candidate fields."""
        # Summary text
        summary_text = c.get("summary", "")
        if not summary_text:
            summary_text = c.get("headline", "")
            
        # Career history text (truncate long descriptions to optimize sequence length and speed up CPU encoding)
        history_parts = []
        for job in c.get("career_history", []):
            desc = job.get('description', '')[:100]
            job_text = f"Title: {job.get('title', '')}. Company: {job.get('company', '')}. Industry: {job.get('industry', '')}. Description: {desc}"
            history_parts.append(job_text)
        history_text = " | ".join(history_parts) if history_parts else "No work experience."
        
        # Skills text
        skills_parts = [s.get("name", "") for s in c.get("skills", [])]
        skills_text = ", ".join(skills_parts) if skills_parts else "No skills listed."
        
        return summary_text, history_text, skills_text

    def get_embeddings(self, candidates):
        """
        Retrieves embeddings for a list of cleaned candidate dicts.
        Uses cached vectors where available, otherwise computes them on the fly.
        """
        missing_candidates = []
        for c in candidates:
            cid = c.get("candidate_id")
            if cid not in self.cache:
                missing_candidates.append(c)
                
        if missing_candidates:
            self._lazy_load_model()
            logger.info(f"Encoding {len(missing_candidates)} missing candidates on the fly...")
            
            summaries_txt = []
            histories_txt = []
            skills_txt = []
            for c in missing_candidates:
                s, h, sk = self.get_candidate_text_representations(c)
                summaries_txt.append(s)
                histories_txt.append(h)
                skills_txt.append(sk)
                
            # Batch encode with larger batch_size to optimize CPU utilization and speed up encoding
            logger.info("Encoding summaries...")
            summaries_emb = self.model.encode(summaries_txt, batch_size=256, show_progress_bar=True)
            logger.info("Encoding career histories...")
            histories_emb = self.model.encode(histories_txt, batch_size=256, show_progress_bar=True)
            logger.info("Encoding skills list...")
            skills_emb = self.model.encode(skills_txt, batch_size=256, show_progress_bar=True)
            
            for idx, c in enumerate(missing_candidates):
                cid = c.get("candidate_id")
                self.cache[cid] = {
                    "summary": summaries_emb[idx],
                    "history": histories_emb[idx],
                    "skills": skills_emb[idx]
                }
                
        # Return structured list matching input candidates order
        result = []
        for c in candidates:
            result.append(self.cache[c.get("candidate_id")])
        return result

    def get_text_embedding(self, text):
        """Generates embedding for a single arbitrary text (e.g. Job Description)."""
        self._lazy_load_model()
        return self.model.encode(text, show_progress_bar=False)
