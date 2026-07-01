import logging
import os
import json
import gzip

# Redirect Hugging Face cache and temp directories to D: drive due to severe C: drive space constraints
os.environ["HF_HOME"] = r"d:\H2S\.hf_cache"
os.environ["TEMP"] = r"d:\H2S\tmp"
os.environ["TMP"] = r"d:\H2S\tmp"
os.makedirs(r"d:\H2S\tmp", exist_ok=True)
os.makedirs(r"d:\H2S\.hf_cache", exist_ok=True)


def get_logger(name="candidate_ranker"):
    """Set up a unified logger for the codebase."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        # Create formatter
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        # Create console handler
        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    return logger

logger = get_logger()

def load_jsonl(file_path):
    """Loads a JSONL or gzipped JSONL file."""
    logger.info(f"Loading data from {file_path}")
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File not found: {file_path}")
    
    candidates = []
    if file_path.endswith('.gz'):
        with gzip.open(file_path, "rt", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    candidates.append(json.loads(line))
    else:
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    candidates.append(json.loads(line))
    
    logger.info(f"Loaded {len(candidates)} records from {file_path}")
    return candidates
