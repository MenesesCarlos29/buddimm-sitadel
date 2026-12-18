"""Step 2 runner: build Silver tables (PC + legal entities) and print Yvelines data profile."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import ProjectPaths, load_settings
from src.silver import (
    build_unique_entities,
    compute_profile_stats,
    filter_brief_scope,
    load_bronze_tables,
    save_silver_outputs,
)


def main() -> None:
    paths = ProjectPaths()
    paths.ensure_dirs()
    settings = load_settings(paths.config_file)

    print(f"Building Silver layer for dep {settings.scope.department} ({settings.scope.department_name})...")
    bronze_df = load_bronze_tables(settings, paths)
    silver_df, funnel = filter_brief_scope(bronze_df, settings)
    entities_df = build_unique_entities(silver_df, settings)
    profile = compute_profile_stats(silver_df, entities_df, funnel)
    permits_path, entities_path, profile_path = save_silver_outputs(
        silver_df, entities_df, profile, settings, paths
    )

    print("\n=== 1. AUDIT FUNNEL (Bronze -> Silver) ===")
    print(f"  Bronze total rows        : {funnel['bronze_total_rows']:,} "
          f"(logements: {funnel['bronze_logements_rows']:,}, locaux: {funnel['bronze_locaux_rows']:,})")
    print(f"  TYPE_DAU in Bronze       : {funnel['type_dau_breakdown_bronze']}")
    print(f"  After TYPE_DAU == 'PC'   : {funnel['after_type_dau_pc_rows']:,} "
          f"(excluded non-PC: {funnel['excluded_non_pc_rows']:,})")
    print(f"  After legal entities     : {funnel['after_legal_entities_rows']:,} "
          f"(excluded individuals: {funnel['excluded_individuals_rows']:,})")
    print(f"  Mixed permits (both CSV) : {funnel['mixed_permits_in_both_tables']:,}")
    print(f"  Unique permits (NUM_DAU) : {funnel['unique_permits_num_dau']:,}")
    print(f"  Unique entities (SIREN)  : {profile['unique_entities_count']:,} "
          f"(missing SIREN rows: {funnel['pm_denom_without_siren']:,})")

    print("\n=== 2. AUTHORIZATION YEARS (unique PC legal-entity permits) ===")
    for year, count in profile["auth_year_distribution"].items():
        print(f"  {year}: {count:,}")

    print("\n=== 3. PROJECT STATUS & MISSINGNESS ===")
    print(f"  ETAT_DAU breakdown       : {profile['etat_dau_distribution']}")
    for col, pct in profile["missing_rates_pct_on_unique_permits"].items():
        print(f"  Missing {col:<20}: {pct:.1f}%")

    print("\n=== 4. ENTITY FREQUENCY & MEDICO-SOCIAL SIGNALS ===")
    print(f"  1 permit only            : {profile['entities_with_1_permit']:,}")
    print(f"  2 to 4 permits           : {profile['entities_with_2_to_4_permits']:,}")
    print(f"  5+ permits (recurrent)   : {profile['entities_with_5_plus_permits']:,}")
    print(f"  Medico-social/health flags (Sitadel columns): "
          f"{profile['medicosocial_flagged_permits']:,} permits across "
          f"{profile['medicosocial_flagged_entities']:,} entities")

    print("\n=== 5. TOP 10 CJ_DEM (Legal form) & APE_DEM (Activity) on unique entities ===")
    print("  Top CJ_DEM :", dict(list(profile["top_15_cj_on_unique_entities"].items())[:10]))
    print("  Top APE_DEM:", dict(list(profile["top_15_ape_on_unique_entities"].items())[:10]))

    print("\nSaved Silver artifacts:")
    print(f"  - {permits_path.name}")
    print(f"  - {entities_path.name}")
    print(f"  - {profile_path.name}")


if __name__ == "__main__":
    main()
