import csv
import os
import subprocess
from src.utils import get_logger
from src.explanation import generate_reasoning

logger = get_logger("export_csv")

def export_top_100_to_csv(ranked_candidates, output_path="submission.csv"):
    """
    Exports the top 100 ranked candidates to a CSV file.
    Validates the submission using the project's validator script.
    """
    logger.info(f"Exporting top 100 candidates to {output_path}...")
    
    # Take exactly top 100
    top_100 = ranked_candidates[:100]
    
    # 1. Open file and write CSV
    os.makedirs(os.path.dirname(os.path.abspath(output_path)) or '.', exist_ok=True)
    with open(output_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        # Header
        writer.writerow(["candidate_id", "rank", "score", "reasoning"])
        
        # Rows
        for cand in top_100:
            cid = cand["candidate_id"]
            rank = cand["rank"]
            score = cand["score"]
            reasoning = generate_reasoning(cand)
            writer.writerow([cid, rank, score, reasoning])
            
    logger.info(f"Top 100 exported successfully to {output_path}.")
    
    # 2. Run validator script
    validator_script = "validate_submission.py"
    if os.path.exists(validator_script):
        logger.info(f"Running validation on {output_path}...")
        try:
            # We run python validate_submission.py output_path
            python_executable = "python"
            # Since we're in a venv, python might be the venv's python
            venv_python = os.path.join(".venv", "Scripts", "python.exe")
            if os.path.exists(venv_python):
                python_executable = venv_python
                
            cmd = [python_executable, validator_script, output_path]
            res = subprocess.run(cmd, capture_output=True, text=True)
            
            if res.returncode == 0:
                logger.info("Validation PASSED! Submission file is compliant with hackathon rules.")
                return True
            else:
                logger.error(f"Validation FAILED (code {res.returncode}):\n{res.stdout}\n{res.stderr}")
                return False
        except Exception as e:
            logger.error(f"Error running validator script: {e}")
    else:
        logger.warning("validate_submission.py not found at repo root. Skipping automated validation.")
    return True
