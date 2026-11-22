"""Streamlit entry point selected by GOLD_SERVING_STACK."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gold_contracts.serving_stack import selected_stack

def main() -> None:
    if selected_stack() == "v2":
        from gold_dashboard.frozen_dashboard import main as run
    else:
        from gold_dashboard.legacy_dashboard import main as run
    run()

if __name__ == "__main__":
    main()
