"""Step 5 runner: compute Buddimm business patterns, CSV insights, and visual reports."""

from pathlib import Path
import sys

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ProjectPaths, load_settings
from src.patterns import generate_all_patterns


def main() -> None:
    paths = ProjectPaths()
    paths.ensure_dirs()
    settings = load_settings(paths.config_file)
    dep = settings.scope.department

    ent_path = paths.gold_dir / f"entities_{dep}_qualified.parquet"
    perm_path = paths.gold_dir / f"permits_{dep}_qualified.parquet"
    if not ent_path.exists() or not perm_path.exists():
        raise FileNotFoundError(
            "Missing Gold Parquet inputs. Run scripts/04_run_llm_agent.py first."
        )

    entities_df = pd.read_parquet(ent_path)
    permits_df = pd.read_parquet(perm_path)
    print(f"Loaded Gold tables: {len(entities_df):,} entities, {len(permits_df):,} unique permits.")

    kpis = generate_all_patterns(entities_df, permits_df, settings, paths)

    print("\n=== BUDDIMM BUSINESS INSIGHTS (YVELINES 78) ===")
    print(
        f"  Assoc./Fond. Medico-social : {kpis['buddimm_assoc_medicosocial_entities']} entities | "
        f"{kpis['buddimm_assoc_medicosocial_permits']} permits | "
        f"{kpis['buddimm_assoc_medicosocial_pct_1_permit']}% with 1 permit only"
    )
    print(
        f"  Assoc./Fond./ESS (Autre)   : {kpis['buddimm_assoc_ess_autre_entities']} entities | "
        f"{kpis['buddimm_assoc_ess_autre_permits']} permits | "
        f"{kpis['buddimm_assoc_ess_autre_pct_1_permit']}% with 1 permit only"
    )
    print(
        f"  Bailleurs sociaux (HLM)    : {kpis['buddimm_bailleur_entities']} entities | "
        f"{kpis['buddimm_bailleur_permits']} permits | "
        f"avg {kpis['buddimm_bailleur_avg_permits']} permits/entity "
        f"({kpis['buddimm_bailleur_pct_1_permit']}% with 1 permit only)"
    )
    print(
        f"  Non determine              : {kpis['non_determine_entities']} entities "
        f"({kpis['non_determine_pct_entities']}% entities / {kpis['non_determine_pct_permits']}% permits)"
    )
    print(
        f"  Shortlist 2022-2026        : {kpis['shortlist_2022_2026_permits']} active target permits "
        f"({kpis['shortlist_2022_2026_assoc_only_permits']} directly filed by Assoc./ESS)"
    )
    print(
        f"  Authorized w/o DOC 22-24   : {kpis['authorized_no_doc_2022_2024_assoc_permits']} Assoc./ESS permits (to verify)"
    )
    print(
        f"  Hidden medico-social       : {kpis['hidden_medicosocial_non_assoc_entities']} non-assoc/non-public entities "
        f"carrying medico-social buildings"
    )

    print("\n  Medico-social permits by family:")
    for fam, cnt in kpis["medicosocial_permits_by_family"].items():
        print(f"    - {fam:<56}: {cnt:3d}")

    print("\n  Top 5 Yvelines communes (Assoc./ESS & medico-social):")
    for row in kpis["top_10_communes"][:5]:
        print(
            f"    - {row['commune_norm']:<26}: {row['nb_target_permits']:2d} permits "
            f"({row['nb_recent_2022_2026']} recent 2022-2026, {row['total_surf_creee_m2']:,.0f} m2)"
        )

    print(
        f"\nSaved 6 insight CSVs + JSON in {paths.gold_dir / 'insights'} "
        f"and 3 PNG figures in {paths.reports_dir / 'figures'}"
    )


if __name__ == "__main__":
    main()
