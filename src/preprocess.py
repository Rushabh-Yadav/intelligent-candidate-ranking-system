import pandas as pd
from datetime import datetime
from src.utils import get_logger

logger = get_logger("preprocess")

def is_honeypot(candidate):
    """
    Detects logical contradictions or impossible values in candidate profile.
    Honeypot profiles are forced to relevance tier 0 and must not be in the top 100.
    """
    signals = candidate.get("redrob_signals", {})
    
    # 1. Active login date preceding signup date
    signup_date_str = signals.get("signup_date")
    last_active_date_str = signals.get("last_active_date")
    if signup_date_str and last_active_date_str:
        try:
            signup_date = datetime.strptime(signup_date_str, "%Y-%m-%d")
            last_active_date = datetime.strptime(last_active_date_str, "%Y-%m-%d")
            if last_active_date < signup_date:
                return True
        except ValueError:
            pass

    # 2. Expected salary min exceeding expected salary max
    salary = signals.get("expected_salary_range_inr_lpa", {})
    sal_min = salary.get("min")
    sal_max = salary.get("max")
    if sal_min is not None and sal_max is not None:
        if sal_min > sal_max:
            return True

    # 3. Expert or Advanced proficiency in multiple skills with 0 months used
    skills = candidate.get("skills", [])
    zero_dur_expert_skills = 0
    for s in skills:
        dur = s.get("duration_months", 0)
        prof = s.get("proficiency", "").lower()
        if dur == 0 and prof in ("expert", "advanced"):
            zero_dur_expert_skills += 1
            if zero_dur_expert_skills >= 2: # Flag if 2 or more expert/advanced skills have 0 duration
                return True

    return False

def normalize_text(text):
    """Normalize text by lowercasing and stripping whitespace."""
    if not text:
        return ""
    return str(text).lower().strip()

def preprocess_candidate(c):
    """
    Extracts and normalizes features from a raw candidate record.
    """
    profile = c.get("profile", {})
    signals = c.get("redrob_signals", {})
    
    # Base profile details
    candidate_id = c.get("candidate_id")
    headline = normalize_text(profile.get("headline", ""))
    summary = normalize_text(profile.get("summary", ""))
    location = normalize_text(profile.get("location", ""))
    country = normalize_text(profile.get("country", ""))
    years_exp = float(profile.get("years_of_experience", 0.0))
    current_title = normalize_text(profile.get("current_title", ""))
    current_company = normalize_text(profile.get("current_company", ""))
    current_company_size = profile.get("current_company_size", "unknown")
    current_industry = normalize_text(profile.get("current_industry", ""))
    
    # Skills list
    skills_list = []
    for s in c.get("skills", []):
        name = normalize_text(s.get("name", ""))
        prof = s.get("proficiency", "beginner").lower()
        dur = int(s.get("duration_months", 0))
        endorsements = int(s.get("endorsements", 0))
        skills_list.append({"name": name, "proficiency": prof, "duration_months": dur, "endorsements": endorsements})
        
    # Career history
    career_history = []
    for job in c.get("career_history", []):
        title = normalize_text(job.get("title", ""))
        company = normalize_text(job.get("company", ""))
        desc = normalize_text(job.get("description", ""))
        dur = int(job.get("duration_months", 0))
        industry = normalize_text(job.get("industry", ""))
        company_size = job.get("company_size", "unknown")
        is_current = bool(job.get("is_current", False))
        career_history.append({
            "title": title,
            "company": company,
            "description": desc,
            "duration_months": dur,
            "industry": industry,
            "company_size": company_size,
            "is_current": is_current,
            "start_date": job.get("start_date"),
            "end_date": job.get("end_date")
        })

    # Education
    education = []
    for edu in c.get("education", []):
        inst = normalize_text(edu.get("institution", ""))
        deg = normalize_text(edu.get("degree", ""))
        field = normalize_text(edu.get("field_of_study", ""))
        tier = edu.get("tier", "unknown").lower()
        start = edu.get("start_year")
        end = edu.get("end_year")
        education.append({
            "institution": inst,
            "degree": deg,
            "field_of_study": field,
            "tier": tier,
            "start_year": start,
            "end_year": end
        })

    return {
        "candidate_id": candidate_id,
        "headline": headline,
        "summary": summary,
        "location": location,
        "country": country,
        "years_of_experience": years_exp,
        "current_title": current_title,
        "current_company": current_company,
        "current_company_size": current_company_size,
        "current_industry": current_industry,
        "skills": skills_list,
        "career_history": career_history,
        "education": education,
        "redrob_signals": signals,
        "raw_record": c  # Keep the raw record for explanations and downstream parsing
    }

def load_and_clean_candidates(candidates_list):
    """
    Takes a list of raw candidate dictionaries, filters duplicates,
    detects and removes honeypots, and normalizes them into preprocessed dicts.
    """
    logger.info("Starting candidates cleaning and preprocessing...")
    seen_ids = set()
    cleaned_candidates = []
    honeypot_count = 0
    duplicate_count = 0
    
    for c in candidates_list:
        cid = c.get("candidate_id")
        if not cid:
            continue
        
        # Deduplication
        if cid in seen_ids:
            duplicate_count += 1
            continue
        seen_ids.add(cid)
        
        # Honeypot detection
        if is_honeypot(c):
            honeypot_count += 1
            continue
            
        preprocessed = preprocess_candidate(c)
        cleaned_candidates.append(preprocessed)
        
    logger.info(f"Preprocessing complete: {len(cleaned_candidates)} clean profiles, "
                f"removed {honeypot_count} honeypots and {duplicate_count} duplicates.")
    return cleaned_candidates
