"""Publish this project as a free Hugging Face Space (the live demo link).

GitHub Actions runs this for you (.github/workflows/deploy-space.yml).
You can also run it by hand:
    HF_TOKEN=... GROQ_API_KEY=... python deploy/deploy_space.py your-hf-name/space-name

What it does, step by step:
1. Creates the Space if it does not exist yet (a Space = a small free server that runs app.py).
2. Saves GROQ_API_KEY as a Space *secret* (hidden; the app reads it as an environment variable).
3. Uploads the Space's own README (it tells Hugging Face: "this is a Gradio app, start app.py").
4. Uploads the project code. Hugging Face then installs requirements.txt and starts the app.
"""
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parent.parent
# Files the live app does not need (tests, notebooks, CI files, the GitHub README).
# results/ IS uploaded: the app reads results/extractions.json for instant sample invoices.
SKIP = [".git*", ".github/*", "tests/*", "logs/*", "deploy/*", "*.ipynb",
        "README.md", "pytest.ini", "*__pycache__*"]


def main(space_id: str) -> None:
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(space_id, repo_type="space", space_sdk="gradio", exist_ok=True)

    if os.environ.get("GROQ_API_KEY"):
        api.add_space_secret(space_id, "GROQ_API_KEY", os.environ["GROQ_API_KEY"])

    api.upload_file(path_or_fileobj=ROOT / "deploy" / "space_README.md", path_in_repo="README.md",
                    repo_id=space_id, repo_type="space", commit_message="Update Space card")
    api.upload_folder(folder_path=ROOT, repo_id=space_id, repo_type="space",
                      ignore_patterns=SKIP, commit_message="Deploy from GitHub")
    print(f"Done. Live demo: https://huggingface.co/spaces/{space_id}")


if __name__ == "__main__":
    if len(sys.argv) != 2 or "/" not in sys.argv[1]:
        sys.exit("Usage: python deploy/deploy_space.py your-hf-name/space-name")
    main(sys.argv[1])
