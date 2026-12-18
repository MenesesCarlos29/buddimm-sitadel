"""Step 4 runner (Layer 3): run LLM agent on ambiguous high-value entities and build Gold tables."""

import argparse
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.agent import build_gold_tables, resolve_llm_config, run_llm_on_candidates
from src.config import ProjectPaths, load_settings


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Layer 3 LLM Agent on flagged ambiguous entities and build Gold Parquet tables."
    )
    parser.add_argument(
        "--provider",
        choices=["gemini", "groq", "ollama"],
        default=None,
        help="Force a specific LLM provider (defaults to auto-detect from .env).",
    )
    parser.add_argument(
        "--skip-llm",
        action="store_true",
        help="Skip live LLM calls and build Gold tables from Layers 1 + 2 + any existing LLM cache.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of ambiguous entities to process (useful for quick tests).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    paths = ProjectPaths()
    paths.ensure_dirs()
    settings = load_settings(paths.config_file)
    dep = settings.scope.department

    entities_path = paths.silver_dir / f"entities_{dep}_rules_api.parquet"
    permits_path = paths.silver_dir / f"sitadel_{dep}_pc_pm.parquet"
    if not entities_path.exists() or not permits_path.exists():
        raise FileNotFoundError(
            "Missing Silver inputs. Run scripts/02_build_silver.py and scripts/03_qualify_rules_api.py first."
        )

    entities_df = pd.read_parquet(entities_path)
    permits_df = pd.read_parquet(permits_path)
    candidates_df = entities_df[entities_df["needs_llm_review"]].copy()
    print(
        f"Loaded {len(entities_df):,} entities ({len(candidates_df)} flagged for Layer 3 LLM) "
        f"and {len(permits_df):,} Silver permit rows."
    )

    cache_path = paths.gold_dir / f"llm_cache_{dep}.json"
    llm_config = None if args.skip_llm else resolve_llm_config(paths.root, args.provider)

    if llm_config is None:
        print(
            "\nLayer 3 note: No LLM API key detected in `.env` (or --skip-llm set). "
            "Building Gold tables cleanly from Layers 1 + 2 (+ any existing cache); "
            "ambiguous entities remain honestly classified as `Non determine`."
        )
    else:
        print(f"\nLayer 3 provider active: {llm_config.provider} ({llm_config.model})")

    llm_cache = run_llm_on_candidates(
        candidates_df=candidates_df,
        config=llm_config,
        cache_path=cache_path,
        limit=args.limit,
    )

    entities_gold, permits_gold, summary = build_gold_tables(
        entities_rules_df=entities_df,
        silver_permits_df=permits_df,
        llm_cache=llm_cache,
        settings=settings,
        paths=paths,
    )

    print("\n=== GOLD QUALIFICATION SUMMARY ===")
    print(f"  Unique legal entities      : {summary['total_entities']:,}")
    print(f"  Unique permits (NUM_DAU)   : {summary['total_unique_permits']:,} "
          f"(mixed consolidated: {summary['mixed_permits_consolidated']:,})")
    print(f"  Medico-social permits      : {summary['medicosocial_permits_consolidated']:,}")
    print(
        f"  Layer 3 LLM status         : {summary['llm_reclassified']} reclassified, "
        f"{summary['llm_confirmed_non_determine']} confirmed Non determine, "
        f"{summary['llm_pending_api_key']} pending API key, "
        f"{summary['llm_error_fallback']} error fallback"
    )
    print("\n  Gold entity distribution:")
    for fam, cnt in summary["family_distribution_entities"].items():
        pct = cnt / summary["total_entities"] * 100
        perm_cnt = summary["family_distribution_permits"].get(fam, 0)
        print(f"    - {fam:<56}: {cnt:4d} entities ({pct:4.1f}%) | {perm_cnt:4d} permits")

    print(
        f"\nSaved Gold Parquet + CSV views in {paths.gold_dir} "
        f"(entities_{dep}_qualified.parquet, permits_{dep}_qualified.parquet, gold_summary_{dep}.json)"
    )


if __name__ == "__main__":
    main()
