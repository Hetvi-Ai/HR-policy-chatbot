import json
import os
from datetime import datetime

LOG_FILE = "logs/query_logs.json"

def log_query(query, result):
    os.makedirs("logs", exist_ok=True)

    log_entry = {
        "query": query,
        "answer": result["answer"],
        "confidence": result["confidence"],
        "timestamp": str(datetime.now())
    }

    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(log_entry) + "\n")
