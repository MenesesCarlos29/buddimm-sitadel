"""Step 3 runner (Layer 1 + Layer 2): enrich priority entities via official API and apply rules."""

import json
from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ProjectPaths, load_settings
from src.enrichment import enrich_sirens_via_api, merge_api_enrichment, select_priority_sirens
from src.rules import apply_deterministic_rules


def main() -> None:
    paths = ProjectPaths()
    paths.ensure_dirs()
    settings = load_settings(paths.config_file)
    dep = settings.scope.department

    entities_path = paths.silver_dir / f"entities_{dep}_unique.parquet"
    if not entities_path.exists():
        raise FileNotFoundError(
            f"Silver entities file missing: {entities_path}. Run scripts/02_build_silver.py first."
        )

    entities_df = pd.read_parquet(entities_path)
    print(f"Loaded {len(entities_df):,} unique entities from {entities_path.name}")

    # Layer 2: Polite official API enrichment on high-value Buddimm cohort
    priority_sirens = select_priority_sirens(entities_df)
    print(f"\nLayer 2: Selected {len(priority_sirens):,} priority SIRENs for Annuaire des Entreprises API")
    cache = enrich_sirens_via_api(priority_sirens, settings, paths)
    enriched_df = merge_api_enrichment(entities_df, cache)

    # Layer 1 + 2: Deterministic qualification rules
    qualified_df = apply_deterministic_rules(enriched_df)

    # Save enriched/qualified intermediate Silver table (+ CSV view)
    out_parquet = paths.silver_dir / f"entities_{dep}_rules_api.parquet"
    qualified_df.to_parquet(out_parquet, index=False)
    views_dir = paths.silver_dir / "views"
    views_dir.mkdir(parents=True, exist_ok=True)
    qualified_df.to_csv(views_dir / f"entities_{dep}_rules_api.csv", index=False, encoding="utf-8")

    # Summary stats
    family_counts = qualified_df["family"].value_counts().to_dict()
    layer_counts = qualified_df["classification_layer"].value_counts().to_dict()
    llm_candidates = qualified_df[qualified_df["needs_llm_review"]].copy()
    ess_found = int(qualified_df["api_est_ess"].sum())
    rna_found = int(qualified_df["api_identifiant_association"].notna().sum())

    summary = {
        "total_entities": int(len(qualified_df)),
        "priority_sirens_queried": int(len(priority_sirens)),
        "api_ess_confirmed": ess_found,
        "api_rna_confirmed": rna_found,
        "family_distribution": {str(k): int(v) for k, v in family_counts.items()},
        "classification_layer_distribution": {str(k): int(v) for k, v in layer_counts.items()},
        "needs_llm_review_count": int(len(llm_candidates)),
    }
    summary_path = paths.silver_dir / f"rules_api_summary_{dep}.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== QUALIFICATION SUMMARY (Layers 1 + 2) ===")
    print(f"  API confirmed ESS entities : {ess_found:,}")
    print(f"  API confirmed RNA codes    : {rna_found:,}")
    print("\n  Family distribution (all 3,849 entities):")
    for fam, cnt in family_counts.items():
        pct = cnt / len(qualified_df) * 100
        print(f"    - {fam:<56}: {cnt:4d} ({pct:4.1f}%)")

    print(f"\n  Flagged for Layer 3 (LLM Agent review): {len(llm_candidates)} high-value ambiguous entities")
    if not llm_candidates.empty:
        sample = llm_candidates[
            ["siren", "denom_sitadel", "cj_sitadel", "ape_sitadel", "nb_permits_unique", "nb_medicosocial_projects"]
        ].head(15)
        print("\n  Sample Layer 3 candidates:")
        print(sample.to_string(index=False))

    print(f"\nSaved: {out_parquet.name} (+ CSV view + {summary_path.name})")


if __name__ == "__main__":
    main()
