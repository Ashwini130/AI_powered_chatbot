from __future__ import annotations

import sys
from pathlib import Path

# Ensure the parent directory is in the path for imports
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

from app.runtime import relaunch_with_project_venv
from app import create_app


def main() -> None:
    relaunch_with_project_venv(PROJECT_ROOT)
    load_dotenv()
    app = create_app()
    chain = app.config["RAG_CHAIN"]

    print("Medical Chatbot CLI (type 'exit' to quit)")
    while True:
      question = input("\nQuestion: ").strip()
      if question.lower() in {"exit", "quit"}:
          break
      result = chain.answer(question)
      print("Answer:", result["answer"])
      print("Sources:")
      for source in result["sources"]:
          score = source.get("score", 0)
          text = source.get("text", "")
          print(f" - [{score:.3f}] {text[:120]}...")


if __name__ == "__main__":
    main()
