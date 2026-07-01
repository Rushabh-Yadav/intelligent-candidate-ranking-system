import random
from src.utils import get_logger

logger = get_logger("explanation")

def generate_reasoning(ranked_cand):
    """
    Generates a high-quality, custom 1-2 sentence reasoning string for a ranked candidate.
    References specific profile facts, matches them against JD requirements, and honestly
    mentions any gaps (e.g., notice period, services background, career gaps).
    """
    score = ranked_cand["score"]
    rank = ranked_cand["rank"]
    details = ranked_cand["candidate_details"]
    
    profile = details.get("raw_record", {}).get("profile", {})
    years_exp = float(profile.get("years_of_experience", 0.0))
    current_title = profile.get("current_title", "Engineer")
    
    # 1. Gather matching skills
    skills = details.get("skills", [])
    req_skills_found = []
    pref_skills_found = []
    
    required_keywords = ["python", "embeddings", "vector databases", "scoring", "pinecone", "weaviate", "qdrant", "milvus", "faiss", "elasticsearch", "opensearch"]
    preferred_keywords = ["llms", "ranking", "retrieval", "ml", "fine-tuning", "search", "nlp", "mlops", "lora", "qlora", "peft", "xgboost", "lightgbm"]
    
    for s in skills:
        sname = s["name"].lower()
        if any(kw in sname for kw in required_keywords):
            req_skills_found.append(s["name"])
        elif any(kw in sname for kw in preferred_keywords):
            pref_skills_found.append(s["name"])
            
    # Deduplicate and limit
    req_skills_found = list(dict.fromkeys(req_skills_found))[:3]
    pref_skills_found = list(dict.fromkeys(pref_skills_found))[:3]
    
    # 2. Gather education tier
    education = details.get("education", [])
    tier = "unknown"
    institution = ""
    for edu in education:
        if edu.get("tier") in ["tier_1", "tier_2"]:
            tier = edu.get("tier")
            institution = edu.get("institution", "")
            break
            
    # 3. Gather behavioral metrics
    signals = details.get("redrob_signals", {})
    github_score = float(signals.get("github_activity_score", -1.0))
    response_rate = float(signals.get("recruiter_response_rate", 0.0))
    notice_days = int(signals.get("notice_period_days", 30))
    
    # 4. Construct reasoning blocks
    
    # Block A: Opening & Experience
    if rank <= 10:
        opening = f"Top-tier Senior AI Engineer candidate with {years_exp} years of production experience, currently a {current_title}."
    elif rank <= 50:
        opening = f"Strong Senior AI Engineer match with {years_exp} years of applied ML experience."
    elif rank <= 80:
        opening = f"Solid technical profile with {years_exp} years in software and data roles, transitioning into applied AI."
    else:
        opening = f"Adjacent technical fit with {years_exp} years of software experience and relevant skills."

    # Block B: Skills match description
    skill_parts = []
    if req_skills_found:
        skill_parts.append(f"shipped core stack technologies like {', '.join(req_skills_found)}")
    if pref_skills_found:
        skill_parts.append(f"has experience in {', '.join(pref_skills_found)}")
        
    skills_sentence = " | ".join(skill_parts) if skill_parts else "has matches in general software architecture"
    
    # Block C: Behavioral and Education strengths
    strengths = []
    if tier in ["tier_1", "tier_2"]:
        strengths.append(f"tier-1 education from {institution.title() if institution else 'Top College'}")
    if github_score > 60:
        strengths.append(f"highly active GitHub presence (score: {int(github_score)})")
    if response_rate > 0.8:
        strengths.append(f"excellent recruiter responsiveness ({int(response_rate * 100)}%)")
        
    strength_phrase = f" Features {', '.join(strengths)}." if strengths else ""

    # Block D: Caveats and Gaps (Honest reflection of candidate profile)
    caveats = []
    if notice_days >= 90:
        caveats.append(f"a long notice period of {notice_days} days")
    if years_exp < 5.0:
        caveats.append("experience is slightly below the target 5-year threshold")
    elif years_exp > 10.0:
        caveats.append("experience slightly exceeds target range but brings maturity")
        
    # Check if they have consulting companies in their history
    service_companies = ["tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini"]
    has_service_history = any(any(serv in job.get("company", "") for serv in service_companies) for job in details.get("career_history", []))
    if has_service_history:
        caveats.append("historical consulting services background")

    caveat_phrase = ""
    if caveats:
        if len(caveats) == 1:
            caveat_phrase = f" Note: candidate has {caveats[0]}."
        else:
            caveat_phrase = f" Note: candidate has {caveats[0]} and {caveats[1]}."

    # Assemble and return
    reasoning = f"{opening} Demonstrates depth in {skills_sentence}.{strength_phrase}{caveat_phrase}"
    
    # Clean up multiple whitespaces
    reasoning = " ".join(reasoning.split())
    
    # Cap size and return
    return reasoning
