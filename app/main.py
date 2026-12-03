"""Ponto de entrada Streamlit do projeto na pasta de entrega."""

from pathlib import Path
from runpy import run_path
import sys


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[1]
    root_path = str(project_root)
    if sys.path[:1] != [root_path]:
        sys.path.insert(0, root_path)
    run_path(str(project_root / "app.py"), run_name="__main__")
