"""
Manually re-index documents from the data directory.
Useful when you add new PDFs or want to refresh the vector store.
"""
import sys
from pathlib import Path

# Ensure the parent directory is in the path for imports
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

from app.runtime import relaunch_with_project_venv
from app import create_app
from app.config import Settings
from app.services.vector_store import build_vector_store


def main() -> None:
    relaunch_with_project_venv(PROJECT_ROOT)
    load_dotenv()

    settings = Settings.from_env()
    vector_store = build_vector_store(settings)
    vector_store.clear()

    app = create_app()
    print("[INFO] Re-indexing complete.")


if __name__ == "__main__":
    main()
