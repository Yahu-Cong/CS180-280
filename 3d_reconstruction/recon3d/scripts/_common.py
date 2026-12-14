"""Small helpers shared by the scripts."""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)          # makes `import r3d` work when a script is run directly

from r3d.common import load_config  # noqa: E402,F401
