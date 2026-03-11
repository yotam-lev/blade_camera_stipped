#!/usr/bin/env python3
"""
Main entry point for the LLaMEA Camera Lens Workspace.
This script provides an interactive CLI to select and run experiments.
"""

import sys
import os
from pathlib import Path

# Identify the project root and blade-framework directory
_PROJECT_ROOT = Path(__file__).parent.resolve()
_BLADE_DIR = _PROJECT_ROOT / "blade-framework"

def run_experiments():
    """
    Sets up the environment and launches the interactive experiment runner.
    """
    # Ensure blade-framework is in sys.path so its modules can be imported
    if str(_BLADE_DIR) not in sys.path:
        sys.path.insert(0, str(_BLADE_DIR))

    # Change to the blade-framework directory to ensure relative paths
    # (like results/ or local data files) are resolved correctly.
    os.chdir(_BLADE_DIR)

    try:
        from cameralens_main import main as cli_main
        cli_main()
    except ImportError as e:
        print(f"Error: Could not import 'cameralens_main' from blade-framework.")
        print(f"Detailed error: {e}")
        sys.exit(1)
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        sys.exit(1)

if __name__ == "__main__":
    run_experiments()
