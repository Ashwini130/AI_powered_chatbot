from pathlib import Path

from dotenv import load_dotenv

from app.runtime import relaunch_with_project_venv
from app import create_app

relaunch_with_project_venv(Path(__file__).resolve().parent)
load_dotenv()
app = create_app()


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8000, debug=True)
