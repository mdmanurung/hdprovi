"""Let the benchmark tests import the benchmark modules by name."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
