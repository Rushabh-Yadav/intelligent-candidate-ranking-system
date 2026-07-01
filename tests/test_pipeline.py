import unittest
import sys
import os

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.preprocess import is_honeypot
from src.parser import JobDescriptionParser
from src.signal_ranker import SignalRanker
from src.hybrid_ranker import HybridRanker

class TestPipeline(unittest.TestCase):
    def setUp(self):
        # Sample clean candidate
        self.clean_candidate = {
            "candidate_id": "CAND_0000001",
            "profile": {
                "headline": "Senior AI Engineer",
                "summary": "Experienced in RAG and vector search.",
                "location": "Noida",
                "country": "India",
                "years_of_experience": 6.5,
                "current_title": "AI Engineer",
                "current_company": "TechCorp",
                "current_company_size": "201-500",
                "current_industry": "Software"
            },
            "skills": [
                {"name": "Python", "proficiency": "expert", "duration_months": 48, "endorsements": 10},
                {"name": "Embeddings", "proficiency": "advanced", "duration_months": 24, "endorsements": 5}
            ],
            "career_history": [
                {
                    "title": "AI Engineer",
                    "company": "TechCorp",
                    "description": "Deployed embeddings and vector databases to production.",
                    "duration_months": 24,
                    "industry": "Software",
                    "company_size": "201-500",
                    "is_current": True,
                    "start_date": "2024-06-01",
                    "end_date": None
                }
            ],
            "education": [
                {
                    "institution": "IIT Bombay",
                    "degree": "B.Tech",
                    "field_of_study": "Computer Science",
                    "start_year": 2016,
                    "end_year": 2020,
                    "tier": "tier_1"
                }
            ],
            "redrob_signals": {
                "profile_completeness_score": 85.0,
                "signup_date": "2020-07-01",
                "last_active_date": "2026-06-25",
                "open_to_work_flag": True,
                "profile_views_received_30d": 50,
                "applications_submitted_30d": 5,
                "recruiter_response_rate": 0.9,
                "avg_response_time_hours": 1.5,
                "skill_assessment_scores": {},
                "connection_count": 500,
                "endorsements_received": 15,
                "notice_period_days": 30,
                "expected_salary_range_inr_lpa": {"min": 20.0, "max": 30.0},
                "preferred_work_mode": "hybrid",
                "willing_to_relocate": True,
                "github_activity_score": 80.0,
                "search_appearance_30d": 120,
                "saved_by_recruiters_30d": 8,
                "interview_completion_rate": 0.95,
                "offer_acceptance_rate": 0.8,
                "verified_email": True,
                "verified_phone": True,
                "linkedin_connected": True
            }
        }

    def test_clean_candidate_not_honeypot(self):
        self.assertFalse(is_honeypot(self.clean_candidate))

    def test_honeypot_active_before_signup(self):
        hp = dict(self.clean_candidate)
        hp["redrob_signals"] = dict(hp["redrob_signals"])
        hp["redrob_signals"]["signup_date"] = "2026-01-01"
        hp["redrob_signals"]["last_active_date"] = "2025-01-01"
        self.assertTrue(is_honeypot(hp))

    def test_honeypot_salary_min_gt_max(self):
        hp = dict(self.clean_candidate)
        hp["redrob_signals"] = dict(hp["redrob_signals"])
        hp["redrob_signals"]["expected_salary_range_inr_lpa"] = {"min": 50.0, "max": 20.0}
        self.assertTrue(is_honeypot(hp))

    def test_honeypot_zero_duration_expert_skills(self):
        hp = dict(self.clean_candidate)
        hp["skills"] = [
            {"name": "Python", "proficiency": "expert", "duration_months": 0, "endorsements": 0},
            {"name": "FAISS", "proficiency": "advanced", "duration_months": 0, "endorsements": 0}
        ]
        self.assertTrue(is_honeypot(hp))

    def test_jd_parser(self):
        parser = JobDescriptionParser()
        data = parser.parse()
        self.assertEqual(data["role"], "Senior AI Engineer")
        self.assertIn("python", data["required_skills"])
        self.assertIn("llms", data["preferred_skills"])

    def test_signal_scoring(self):
        parser = JobDescriptionParser()
        jd_data = parser.parse()
        ranker = SignalRanker(jd_data)
        
        # Test individual signal components
        skills_score = ranker.score_skills(self.clean_candidate)
        career_score = ranker.score_career(self.clean_candidate)
        behavior_score = ranker.score_behavior(self.clean_candidate)
        education_score = ranker.score_education(self.clean_candidate)
        availability_score = ranker.score_availability(self.clean_candidate)
        
        self.assertTrue(0.0 <= skills_score <= 1.0)
        self.assertTrue(0.0 <= career_score <= 1.0)
        self.assertTrue(0.0 <= behavior_score <= 1.0)
        self.assertTrue(0.0 <= education_score <= 1.0)
        self.assertTrue(0.0 <= availability_score <= 1.0)

if __name__ == '__main__':
    unittest.main()
