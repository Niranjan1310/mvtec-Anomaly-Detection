"""Verify dataset integrity and print per-category counts."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pathlib import Path

from src.config import load_config


def count_images(directory: Path) -> int:
    """Count image files in a directory."""
    if not directory.exists():
        return 0
    return len([f for f in os.listdir(directory)
                if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp"))])


def verify_category(data_dir: Path, category: str) -> dict:
    """Verify a single category's data.

    Args:
        data_dir: Root data directory.
        category: Category name.

    Returns:
        Dict with counts.
    """
    cat_dir = data_dir / category
    if not cat_dir.exists():
        return {"error": f"Category directory not found: {cat_dir}"}

    result = {"category": category}

    # Train
    train_good = count_images(cat_dir / "train" / "good")
    result["train_good"] = train_good

    # Test
    test_dir = cat_dir / "test"
    test_good = 0
    test_defective = 0
    defect_types = {}

    if test_dir.exists():
        for defect_type in sorted(os.listdir(test_dir)):
            type_dir = test_dir / defect_type
            if not type_dir.is_dir():
                continue
            count = count_images(type_dir)
            if defect_type == "good":
                test_good = count
            else:
                test_defective += count
                defect_types[defect_type] = count

    result["test_good"] = test_good
    result["test_defective"] = test_defective
    result["defect_types"] = defect_types
    result["total_test"] = test_good + test_defective

    # Ground truth masks
    gt_dir = cat_dir / "ground_truth"
    gt_count = 0
    if gt_dir.exists():
        for defect_type in os.listdir(gt_dir):
            type_dir = gt_dir / defect_type
            if type_dir.is_dir():
                gt_count += count_images(type_dir)
    result["ground_truth_masks"] = gt_count

    return result


def main() -> None:
    """Verify dataset and print report."""
    config = load_config()
    data_dir = Path(config["project"]["data_dir"])

    print("=" * 70)
    print("DATASET VERIFICATION")
    print("=" * 70)

    if not data_dir.exists():
        print(f"\n  ERROR: Data directory not found: {data_dir}")
        print(f"\n  Please download the MVTec AD dataset:")
        print(f"  1. Go to https://www.mvtec.com/company/research/datasets/mvtec-ad")
        print(f"  2. Download and extract to: {data_dir.absolute()}")
        print(f"  3. Each category should have train/test/ground_truth folders")
        return

    all_categories = config["data"]["all_categories"]
    active_categories = config["data"]["categories"]

    print(f"\n  Data directory: {data_dir.absolute()}")
    print(f"  Active categories: {active_categories}")
    print()

    print(f"{'Category':<15} {'Train':>6} {'TestOK':>7} {'TestDef':>8} {'GT':>5} {'Defect Types'}")
    print("-" * 70)

    for cat in all_categories:
        result = verify_category(data_dir, cat)
        if "error" in result:
            print(f"  {cat:<15} NOT FOUND")
            continue

        active = " *" if cat in active_categories else ""
        defect_str = ", ".join(f"{k}({v})" for k, v in result["defect_types"].items())
        print(f"  {cat:<15}{active} {result['train_good']:>5} {result['test_good']:>7} "
              f"{result['test_defective']:>8} {result['ground_truth_masks']:>5}  {defect_str}")

    print("\n  (* = active categories for training)")


if __name__ == "__main__":
    main()
