import re
from datetime import datetime
from rapidfuzz import fuzz
from src.utils import get_logger

logger = get_logger("signal_ranker")

# Skill synonym map for fuzzy matching
SKILL_MAPS = {
    "python": ["python", "py", "cpython", "pypy"],
    "embeddings": ["embeddings", "sentence-transformers", "sentence transformers", "word2vec", "bert", "embeddings-based", "bge", "e5"],
    "vector databases": ["vector database", "vector search", "pinecone", "weaviate", "qdrant", "milvus", "faiss", "elasticsearch", "opensearch", "vector db"],
    "llms": ["llms", "large language models", "llm", "gpt", "claude", "llama", "mistral", "rag", "langchain", "llamaindex"],
    "ranking": ["ranking", "learning to rank", "learning-to-rank", "ndcg", "re-ranking", "reranking", "mrr", "map", "reciprocal rank"],
    "retrieval": ["retrieval", "information retrieval", "dense retrieval", "sparse retrieval", "hybrid retrieval", "bm25", "search retrieval"],
    "ml": ["ml", "machine learning", "supervised learning", "unsupervised learning", "scikit-learn", "xgboost", "lightgbm", "scikit"],
    "fine-tuning": ["fine-tuning", "finetuning", "fine tuning", "lora", "qlora", "peft", "sft"],
    "search": ["search", "search engine", "elasticsearch", "hybrid search", "semantic search"],
    "nlp": ["nlp", "natural language processing", "text processing", "spacy", "nltk"],
    "mlops": ["mlops", "ml pipelines", "mlflow", "wandb", "weights & biases", "model deployment", "model monitoring", "triton"],
    "scoring": ["scoring", "ndcg", "mrr", "map", "eval", "evaluation", "metrics"]
}

REQUIRED_SKILLS = ["python", "embeddings", "vector databases", "scoring"]
PREFERRED_SKILLS = ["llms", "ranking", "retrieval", "ml", "fine-tuning", "search", "nlp", "mlops"]

class SignalRanker:
    def __init__(self, parser_data):
        self.parser_data = parser_data
        self.current_date = datetime(2026, 6, 29) # Hardcoded system reference date
        self.skill_match_cache = {}

    def is_skill_match(self, target_name, cand_skill_name):
        cache_key = (target_name, cand_skill_name)
        if cache_key in self.skill_match_cache:
            return self.skill_match_cache[cache_key]

        synonyms = SKILL_MAPS.get(target_name, [target_name])
        
        # 1. Direct check
        for syn in synonyms:
            if syn in cand_skill_name or cand_skill_name in syn:
                res = ("direct", syn)
                self.skill_match_cache[cache_key] = res
                return res

        # 2. Fuzzy check (only if they share at least one word of length >= 3 to save CPU cycles)
        cand_words = set(w for w in cand_skill_name.split() if len(w) >= 3)
        for syn in synonyms:
            syn_words = set(w for w in syn.split() if len(w) >= 3)
            if syn_words.intersection(cand_words):
                ratio = fuzz.partial_ratio(syn, cand_skill_name)
                if ratio > 85:
                    res = ("fuzzy", syn)
                    self.skill_match_cache[cache_key] = res
                    return res

        res = (None, None)
        self.skill_match_cache[cache_key] = res
        return res

    def score_skills(self, candidate):
        """
        Scores candidate skills based on matching against required and preferred skills.
        Weights required skills higher. Incorporates duration and proficiency.
        """
        cand_skills = {s["name"].lower(): s for s in candidate.get("skills", [])}
        
        # We also look at the candidate's headline and summary for extra skill context
        profile_text = f"{candidate.get('headline', '')} {candidate.get('summary', '')}".lower()
        
        def match_skill(target_name):
            best_match_score = 0.0
            
            # 1. Look for match in candidate skills list
            for cand_skill_name, s_obj in cand_skills.items():
                match_type, matched_syn = self.is_skill_match(target_name, cand_skill_name)
                if match_type == "direct":
                    # Base score on proficiency
                    prof = s_obj.get("proficiency", "beginner").lower()
                    prof_mult = {"expert": 1.0, "advanced": 0.85, "intermediate": 0.7, "beginner": 0.4}.get(prof, 0.4)
                    
                    # Duration bonus
                    dur_months = s_obj.get("duration_months", 0)
                    dur_mult = min(1.0, 0.5 + (dur_months / 48.0)) # max strength at 4 years
                    
                    score = prof_mult * dur_mult
                    best_match_score = max(best_match_score, score)
                elif match_type == "fuzzy":
                    best_match_score = max(best_match_score, 0.5)
            
            # 2. Check profile summary/headline as fallback (use fast substring pre-filter before running regex)
            if best_match_score == 0.0:
                synonyms = SKILL_MAPS.get(target_name, [target_name])
                for syn in synonyms:
                    if syn in profile_text:
                        pattern = re.compile(r'\b' + re.escape(syn) + r'\b')
                        if pattern.search(profile_text):
                            best_match_score = 0.4
                            break
            
            return best_match_score

        # Calculate scores for Required vs Preferred
        req_scores = [match_skill(s) for s in REQUIRED_SKILLS]
        pref_scores = [match_skill(s) for s in PREFERRED_SKILLS]
        
        # Weighted average
        # Required skills are weighted 2.0x, Preferred skills 1.0x
        total_weight = (len(REQUIRED_SKILLS) * 2.0) + (len(PREFERRED_SKILLS) * 1.0)
        weighted_score = (sum(req_scores) * 2.0 + sum(pref_scores) * 1.0) / total_weight
        
        return max(0.0, min(1.0, weighted_score))

    def score_career(self, candidate):
        """
        Scores candidate career history:
        - Total years of experience (optimal: 5-9 years)
        - Technical roles matching Senior AI Engineer (penalizes keyword stuffers like Marketing Manager)
        - IT services company penalty (TCS, Infosys, etc. penalty)
        - Research only / No production experience penalty
        - Large career gaps penalty
        """
        years_exp = candidate.get("years_of_experience", 0.0)
        current_title = candidate.get("current_title", "")
        summary = candidate.get("summary", "")
        career_history = candidate.get("career_history", [])
        
        # 1. Experience Years Score
        if 5.0 <= years_exp <= 9.0:
            exp_score = 1.0
        elif 4.0 <= years_exp < 5.0 or 9.0 < years_exp <= 10.0:
            exp_score = 0.8
        elif 3.0 <= years_exp < 4.0 or 10.0 < years_exp <= 12.0:
            exp_score = 0.6
        elif years_exp < 3.0 or years_exp > 15.0:
            exp_score = 0.2
        else:
            exp_score = 0.4

        # 2. Technical Title Check (detects non-tech role stuffers)
        tech_title_score = 0.5
        tech_keywords = ["engineer", "developer", "scientist", "programmer", "architect", "analyst", "lead", "tech", "specialist"]
        ai_ml_keywords = ["ai", "machine learning", "ml", "nlp", "retrieval", "search", "dense", "vector"]
        
        # If current title contains tech keywords, score goes up
        has_tech_keyword = any(kw in current_title for kw in tech_keywords)
        has_ai_ml_keyword = any(kw in current_title for kw in ai_ml_keywords)
        
        if has_tech_keyword:
            tech_title_score = 0.8
            if has_ai_ml_keyword:
                tech_title_score = 1.0
        
        # If current title is non-technical (e.g. Marketing Manager, Accountant, HR, Sales)
        non_tech_keywords = ["marketing", "accountant", "sales", "hr manager", "human resources", "recruiter", "designer", "content writer", "financial"]
        is_non_tech = any(kw in current_title for kw in non_tech_keywords)
        if is_non_tech and not has_ai_ml_keyword:
            tech_title_score = 0.1 # Heavily penalize non-technical current roles

        # 3. IT Services / Consulting Penalty
        # If ALL companies in history are consulting services firms
        service_companies = self.parser_data.get("avoid_companies", [])
        all_services = True if career_history else False
        for job in career_history:
            comp = job.get("company", "")
            is_service = any(serv in comp for serv in service_companies)
            if not is_service:
                all_services = False
                break
                
        services_multiplier = 0.15 if all_services else 1.0

        # 4. Research Only / No Production Experience Penalty
        research_terms = ["researcher", "research intern", "academic", "phd scholar", "thesis", "university laboratory", "student researcher"]
        prod_terms = ["production", "shipped", "deployed", "implemented", "scale", "infrastructure", "system", "product", "latency", "real-time"]
        
        full_career_text = summary + " " + " ".join([j.get("description", "") + " " + j.get("title", "") for j in career_history])
        
        has_research = any(t in full_career_text for t in research_terms)
        has_production = any(t in full_career_text for t in prod_terms)
        
        research_multiplier = 0.3 if (has_research and not has_production) else 1.0

        # 5. Career Gap Penalty
        # Calculate gaps in months between consecutive roles
        has_large_gap = False
        if len(career_history) > 1:
            for idx in range(len(career_history) - 1):
                job1 = career_history[idx] # Newer
                job2 = career_history[idx+1] # Older
                
                end_date_str = job2.get("end_date")
                start_date_str = job1.get("start_date")
                
                if end_date_str and start_date_str and len(end_date_str) >= 7 and len(start_date_str) >= 7:
                    # Quick integer math to check if gap is greater than 12 months (roughly 1 year)
                    # Avoids slow datetime.strptime parsing inside 100K loop
                    try:
                        y1, m1 = int(start_date_str[:4]), int(start_date_str[5:7])
                        y2, m2 = int(end_date_str[:4]), int(end_date_str[5:7])
                        gap_months = (y1 - y2) * 12 + (m1 - m2)
                        if gap_months > 12:
                            has_large_gap = True
                            break
                    except ValueError:
                        pass
                    
        gap_multiplier = 0.7 if has_large_gap else 1.0

        # Combine career subscores
        career_score = (0.5 * exp_score + 0.5 * tech_title_score) * services_multiplier * research_multiplier * gap_multiplier
        return max(0.0, min(1.0, career_score))

    def score_behavior(self, candidate):
        """
        Scores candidate behavioral signals.
        Combines: recruiter response rate, github activity, interview completion rate,
        offer acceptance rate, profile completeness, saves, profile views, and avg response time.
        """
        signals = candidate.get("redrob_signals", {})
        
        # 1. Recruiter Response Rate (0 to 1)
        resp_rate = float(signals.get("recruiter_response_rate", 0.0))
        
        # 2. GitHub Activity Score (0 to 100, -1 if no github)
        gh_score = float(signals.get("github_activity_score", -1.0))
        gh_factor = 0.0 if gh_score == -1.0 else (gh_score / 100.0)
        
        # 3. Interview Completion Rate (0 to 1)
        int_rate = float(signals.get("interview_completion_rate", 0.0))
        
        # 4. Offer Acceptance Rate (0 to 1, -1 if no history)
        off_rate = float(signals.get("offer_acceptance_rate", -1.0))
        off_factor = 0.5 if off_rate == -1.0 else off_rate
        
        # 5. Profile Completeness Score (0 to 100)
        prof_complete = float(signals.get("profile_completeness_score", 0.0)) / 100.0
        
        # 6. Recruiter Saves & Profile Views (capped)
        saves = min(1.0, float(signals.get("saved_by_recruiters_30d", 0)) / 10.0)
        views = min(1.0, float(signals.get("profile_views_received_30d", 0)) / 100.0)
        
        # 7. Avg Response Time Hours (smaller is better)
        resp_time = float(signals.get("avg_response_time_hours", 24.0))
        if resp_time <= 2.0:
            time_factor = 1.0
        elif resp_time <= 24.0:
            time_factor = 0.8
        elif resp_time <= 72.0:
            time_factor = 0.5
        else:
            time_factor = 0.1
            
        # Weighted combination of signals
        behavior_score = (
            0.25 * resp_rate + 
            0.15 * gh_factor + 
            0.15 * int_rate + 
            0.10 * off_factor + 
            0.10 * prof_complete + 
            0.10 * saves + 
            0.05 * views + 
            0.10 * time_factor
        )
        return max(0.0, min(1.0, behavior_score))

    def score_education(self, candidate):
        """
        Scores candidate education:
        - Tier score (tier_1 gets highest, down to tier_4 and unknown)
        - Field of study score (CS, IT, ML, EE get bonus)
        """
        education = candidate.get("education", [])
        if not education:
            return 0.2 # Baseline for no education listed
            
        # Take the best degree in their education history
        best_edu_score = 0.0
        for edu in education:
            tier = edu.get("tier", "unknown").lower()
            tier_score = {"tier_1": 1.0, "tier_2": 0.8, "tier_3": 0.6, "tier_4": 0.4}.get(tier, 0.2)
            
            field = edu.get("field_of_study", "").lower()
            field_score = 0.5
            tech_fields = ["computer", "machine learning", "artificial intelligence", "data science", "information technology", "software", "electrical", "mathematics", "statistics"]
            if any(tf in field for tf in tech_fields):
                field_score = 1.0
                
            edu_score = (0.7 * tier_score) + (0.3 * field_score)
            best_edu_score = max(best_edu_score, edu_score)
            
        return best_edu_score

    def score_recency(self, candidate):
        """
        Scores candidate recency of activity based on signals.last_active_date.
        """
        signals = candidate.get("redrob_signals", {})
        active_date_str = signals.get("last_active_date")
        if not active_date_str:
            return 0.1
            
        try:
            active_date = datetime.strptime(active_date_str, "%Y-%m-%d")
            delta_days = (self.current_date - active_date).days
            
            if delta_days <= 7:
                return 1.0
            elif delta_days <= 30:
                return 0.8
            elif delta_days <= 90:
                return 0.5
            elif delta_days <= 180:
                return 0.3
            else:
                return 0.1
        except ValueError:
            return 0.1

    def score_availability(self, candidate):
        """
        Scores availability:
        - open_to_work_flag (True is best)
        - notice_period_days (shorter is better)
        - willing_to_relocate bonus
        """
        signals = candidate.get("redrob_signals", {})
        
        open_to_work = 1.0 if bool(signals.get("open_to_work_flag", False)) else 0.3
        
        notice_days = float(signals.get("notice_period_days", 90.0))
        # notice days score: 0 days = 1.0, 30 days = 0.8, 60 days = 0.5, 90 days = 0.3, 180 days = 0.1
        if notice_days <= 0:
            notice_score = 1.0
        elif notice_days <= 30:
            notice_score = 0.85
        elif notice_days <= 60:
            notice_score = 0.6
        elif notice_days <= 90:
            notice_score = 0.3
        else:
            notice_score = 0.1
            
        willing_relocate = 1.0 if bool(signals.get("willing_to_relocate", False)) else 0.5
        
        availability_score = (0.5 * open_to_work) + (0.4 * notice_score) + (0.1 * willing_relocate)
        return max(0.0, min(1.0, availability_score))
