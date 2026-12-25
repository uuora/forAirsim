"""Generate one directly executable G4 reference trajectory."""

import argparse
import json
from pathlib import Path

from improved_toppquad import clean_retime_plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_plan", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    base = json.loads(args.base_plan.read_text(encoding="utf-8-sig"))
    model = json.loads(args.model.read_text(encoding="utf-8-sig"))
    plan = clean_retime_plan(base, model)
    args.output.write_text(json.dumps(plan, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                           encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
