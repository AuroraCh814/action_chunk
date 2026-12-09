"""Resolve locally regenerated results or the archived inputs to the paper experiments."""
from pathlib import Path

HERE = Path(__file__).resolve().parent

def result_path(filename):
    generated = HERE / filename
    if generated.exists():
        return generated
    archived_name = "static_certificates.json" if filename == "static_results.json" else filename
    return HERE.parent / "inputs" / archived_name
