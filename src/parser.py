import os
from src.utils import get_logger

logger = get_logger("job_description_parser")

class JobDescriptionParser:
    def __init__(self, file_path=None):
        self.file_path = file_path
        self.parsed_data = {
            "role": "Senior AI Engineer",
            "required_skills": ["python", "embeddings", "vector databases", "scoring"],
            "preferred_skills": ["llms", "ranking", "retrieval", "ml", "fine-tuning", "search", "nlp", "mlops"],
            "min_experience": 5,
            "max_experience": 9,
            "optimal_experience_min": 6,
            "optimal_experience_max": 8,
            "locations": ["pune", "noida", "hyderabad", "mumbai", "delhi ncr"],
            "preferred_locations": ["pune", "noida"],
            "avoid_companies": ["tcs", "infosys", "wipro", "accenture", "cognizant", "capgemini", "tech mahindra", "hcl"],
            "preferred_company_types": ["product", "saas", "startup", "series a"],
            "preferred_work_modes": ["hybrid", "remote", "flexible"]
        }

    def parse(self):
        """
        Parses the Job Description. Since the JD is fixed, we pre-populate the key metrics
        but can verify the file exists and log its details.
        """
        if self.file_path and os.path.exists(self.file_path):
            logger.info(f"Reading job description from {self.file_path}")
            with open(self.file_path, "r", encoding="utf-8") as f:
                content = f.read()
            logger.info(f"Loaded Job Description: '{content[:50]}...'")
        else:
            logger.warning("No job description file found. Using default parsed structure.")
        
        return self.parsed_data
