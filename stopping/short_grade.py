"""stopping/settle_grade.py for the files of this study.    python stopping/short_grade.py --data ... --replies ..."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stopping import short_common  # noqa: E402,F401
from stopping import settle_grade  # noqa: E402

if __name__ == "__main__":
    settle_grade.main()
