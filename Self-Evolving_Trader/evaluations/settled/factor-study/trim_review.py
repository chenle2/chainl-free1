from pathlib import Path
import sys
from decision_archive import archive
import trim_lesson


def main(t):
    data = trim_lesson.assess(t)
    for item in data["items"]:
        item["other"] = {
            name: {str(idx): outcome for idx, outcome in alternatives.items()}
            for name, alternatives in item["other"].items()
        }
    archive(f"trim-revision-{t}", data, Path(trim_lesson.__file__))


if __name__ == "__main__":
    main(int(sys.argv[1]))
