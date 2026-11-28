"""Build the prepared data and the fixed split from the raw CHAKSU and PAPILA downloads.

Run the three steps in order: inventory, prepare, split. See docs/data_preprocessing.md.
  train, validation  CHAKSU train release, used freely while building models
  in_domain_test     CHAKSU test release, used only once a model is final
  external_test      PAPILA, a different hospital and camera, used only once a model is final
"""
import argparse
import json
from pathlib import Path

from inventory import inventory
from pipeline_files import load_config
from preparation import prepare
from splitting import split

REPO = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["inventory", "prepare", "split"])
    parser.add_argument("--config", type=Path, default=REPO / "configs" / "data_preparation.json")
    parser.add_argument("--out", type=Path, default=REPO / "runs" / "prep")
    parser.add_argument("--limit", type=int, default=0, help="prepare only this many photos, as a quick test")
    parser.add_argument("--patient-groups", type=Path, help="CSV of image_id,patient_id for CHAKSU photos")
    parser.add_argument("--allow-provisional", action="store_true",
                        help="split even though some patients are unknown or duplicate reviews are pending")
    parser.add_argument("--limitation-note", default="",
                        help="needed with --allow-provisional: what is not checked and why that is acceptable")
    args = parser.parse_args()
    config = load_config(args.config)
    out = args.out.resolve()

    if args.command == "inventory":
        inventory(config, out)
        return
    if json.loads((out / "config.resolved.json").read_text()) != config:
        parser.error("The config has changed since the inventory step. Start again in a new output folder.")
    if args.command == "prepare":
        prepare(config, out, args.limit)
    else:
        split(config, out, args.patient_groups, args.allow_provisional, args.limitation_note)


if __name__ == "__main__":
    main()
