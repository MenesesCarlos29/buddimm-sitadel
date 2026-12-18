"""Silver-layer cleaning, scope filtering, entity deduplication, and data profiling."""

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import ProjectPaths, Settings

ETAT_DAU_LABELS: dict[str, str] = {
    "2": "Autorise",
    "4": "Annule",
    "5": "Commence",
    "6": "Termine",
}

NATURE_PROJET_LABELS: dict[str, str] = {
    "1": "Nouvelle construction",
    "2": "Travaux sur existant",
}

TYPE_SERVICE_PUBLIC_LABELS: dict[str, str] = {
    "1": "Transport",
    "2": "Enseignement et recherche",
    "3": "Sante",
    "4": "Action sociale",
    "5": "Ouvrage special",
    "6": "Culture et loisir",
    "7": "Non rempli",
    "8": "Plusieurs types",
}

SELECTED_COLUMNS: list[str] = [
    "DEP_CODE",
    "DEP_LIBELLE",
    "COMM",
    "TYPE_DAU",
    "NUM_DAU",
    "ETAT_DAU",
    "DATE_REELLE_AUTORISATION",
    "DATE_REELLE_DOC",
    "DATE_REELLE_DAACT",
    "AN_DEPOT",
    "DPC_AUT",
    "APE_DEM",
    "CJ_DEM",
    "DENOM_DEM",
    "SIREN_DEM",
    "SIRET_DEM",
    "CODPOST_DEM",
    "LOCALITE_DEM",
    "REC_ARCHI",
    "ADR_LOCALITE_TER",
    "ADR_CODPOST_TER",
    "SUPERFICIE_TERRAIN",
    "NATURE_PROJET_DECLAREE",
    "DESTINATION_PRINCIPALE",
    "SURF_HAB_CREEE",
    "SURF_LOC_CREEE",
    "SURF_PUB_CREEE",
    "TYPE_SERVICE_PUBLIC",
    "NB_LGT_TOT_CREES",
    "NB_LGT_PRET_LOC_SOCIAL",
    "RES_PERS_AGEES",
    "RES_HANDICAPES",
    "RES_SOCIALE",
    "RES_HOTEL_SOCIALE",
]

NUMERIC_COLUMNS: list[str] = [
    "SUPERFICIE_TERRAIN",
    "SURF_HAB_CREEE",
    "SURF_LOC_CREEE",
    "SURF_PUB_CREEE",
    "NB_LGT_TOT_CREES",
    "NB_LGT_PRET_LOC_SOCIAL",
]


def _clean_text(series: pd.Series) -> pd.Series:
    """Trim whitespace and normalize empty strings to missing values (NA)."""
    cleaned = series.astype("string").str.strip()
    return cleaned.replace({"": pd.NA, "nan": pd.NA, "None": pd.NA})


def load_bronze_tables(settings: Settings, paths: ProjectPaths) -> pd.DataFrame:
    """Load Bronze logements and locaux CSVs, select core columns, and unify them."""
    dep = settings.scope.department
    sources = [
        ("logements", paths.bronze_dir / f"sitadel_{dep}_logements.csv"),
        ("locaux", paths.bronze_dir / f"sitadel_{dep}_locaux.csv"),
    ]

    frames: list[pd.DataFrame] = []
    for table_name, csv_path in sources:
        if not csv_path.exists():
            raise FileNotFoundError(
                f"Bronze file missing: {csv_path}. Run scripts/01_download_bronze.py first."
            )
        df = pd.read_csv(csv_path, sep=";", dtype=str, low_memory=False)
        # Ensure all target columns exist in both tables (logements-only / locaux-only become NA)
        for col in SELECTED_COLUMNS:
            if col not in df.columns:
                df[col] = pd.NA
        sub = df[SELECTED_COLUMNS].copy()
        sub["source_table"] = table_name
        frames.append(sub)

    combined = pd.concat(frames, ignore_index=True)

    # Clean key string columns
    text_cols = [c for c in SELECTED_COLUMNS if c not in NUMERIC_COLUMNS]
    for col in text_cols:
        combined[col] = _clean_text(combined[col])

    # Normalize SIREN to 9-digit zero-padded string where present
    siren_digits = combined["SIREN_DEM"].str.replace(r"\D", "", regex=True)
    combined["SIREN_DEM"] = siren_digits.where(siren_digits.str.len() == 9, pd.NA)

    # Convert numeric columns safely
    for col in NUMERIC_COLUMNS:
        combined[col] = pd.to_numeric(combined[col], errors="coerce")

    # Derive readable labels and authorization year
    combined["auth_year"] = pd.to_numeric(
        combined["DATE_REELLE_AUTORISATION"].str.slice(0, 4), errors="coerce"
    ).astype("Int64")
    combined["etat_label"] = combined["ETAT_DAU"].map(ETAT_DAU_LABELS).fillna("Inconnu")
    combined["nature_label"] = (
        combined["NATURE_PROJET_DECLAREE"].map(NATURE_PROJET_LABELS).fillna("Inconnu")
    )
    combined["service_public_label"] = combined["TYPE_SERVICE_PUBLIC"].map(
        TYPE_SERVICE_PUBLIC_LABELS
    )

    # Flag permits whose building characteristics explicitly point to health/social/medico-social use
    combined["is_medicosocial_project"] = (
        (combined["RES_PERS_AGEES"] == "1")
        | (combined["RES_HANDICAPES"] == "1")
        | (combined["RES_SOCIALE"] == "1")
        | (combined["RES_HOTEL_SOCIALE"] == "1")
        | (combined["TYPE_SERVICE_PUBLIC"].isin(["3", "4"]))
    ).fillna(False)

    return combined


def filter_brief_scope(
    bronze_df: pd.DataFrame, settings: Settings
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Filter Bronze data to the exact brief scope and return an audit funnel."""
    funnel: dict[str, Any] = {
        "department": settings.scope.department,
        "bronze_total_rows": int(len(bronze_df)),
        "bronze_logements_rows": int((bronze_df["source_table"] == "logements").sum()),
        "bronze_locaux_rows": int((bronze_df["source_table"] == "locaux").sum()),
        "type_dau_breakdown_bronze": {
            str(k): int(v) for k, v in bronze_df["TYPE_DAU"].value_counts(dropna=False).items()
        },
    }

    # Filter 1: Keep only target TYPE_DAU (PC = permis de construire)
    df_pc = bronze_df[bronze_df["TYPE_DAU"] == settings.scope.type_dau].copy()
    funnel["after_type_dau_pc_rows"] = int(len(df_pc))
    funnel["excluded_non_pc_rows"] = int(len(bronze_df) - len(df_pc))

    # Filter 2: Keep only legal entities (personnes morales with SIREN or DENOM)
    has_siren = df_pc["SIREN_DEM"].notna()
    has_denom = df_pc["DENOM_DEM"].notna()
    if settings.scope.only_legal_entities:
        df_pm = df_pc[has_siren | has_denom].copy()
    else:
        df_pm = df_pc.copy()

    funnel["after_legal_entities_rows"] = int(len(df_pm))
    funnel["excluded_individuals_rows"] = int(len(df_pc) - len(df_pm))
    funnel["pm_with_siren_and_denom"] = int((df_pm["SIREN_DEM"].notna() & df_pm["DENOM_DEM"].notna()).sum())
    funnel["pm_denom_without_siren"] = int((df_pm["SIREN_DEM"].isna() & df_pm["DENOM_DEM"].notna()).sum())
    funnel["pm_siren_without_denom"] = int((df_pm["SIREN_DEM"].notna() & df_pm["DENOM_DEM"].isna()).sum())

    # Check mixed permits appearing in both logements and locaux CSVs (same NUM_DAU)
    table_counts_per_dau = df_pm.groupby("NUM_DAU")["source_table"].nunique()
    mixed_daus = set(table_counts_per_dau[table_counts_per_dau > 1].index)
    df_pm["is_mixed_permit"] = df_pm["NUM_DAU"].isin(mixed_daus)

    funnel["unique_permits_num_dau"] = int(df_pm["NUM_DAU"].nunique())
    funnel["mixed_permits_in_both_tables"] = int(len(mixed_daus))
    funnel["unique_siren_count"] = int(df_pm["SIREN_DEM"].nunique(dropna=True))

    return df_pm, funnel


def _first_non_null(series: pd.Series) -> Any:
    """Return the most frequent non-null value (or NA if all values are missing)."""
    non_null = series.dropna()
    if non_null.empty:
        return pd.NA
    modes = non_null.mode()
    return modes.iloc[0] if not modes.empty else non_null.iloc[0]


def build_unique_entities(silver_df: pd.DataFrame, settings: Settings) -> pd.DataFrame:
    """Aggregate Silver permits to one row per unique legal entity (keyed by SIREN)."""
    # Build a stable entity key: SIREN when available, fallback to normalized DENOM
    df = silver_df.copy()
    df["entity_key"] = df["SIREN_DEM"].fillna("NOSIREN::" + df["DENOM_DEM"].fillna("UNKNOWN"))

    # Deduplicate mixed permits before summing permit counts/surfaces where needed
    rows: list[dict[str, Any]] = []
    dataset_url = str(settings.sources.dataset_page)

    for entity_key, grp in df.groupby("entity_key", sort=False):
        siren = _first_non_null(grp["SIREN_DEM"])
        unique_daus = grp.drop_duplicates(subset=["NUM_DAU"])
        n_log = int(grp.loc[grp["source_table"] == "logements", "NUM_DAU"].nunique())
        n_loc = int(grp.loc[grp["source_table"] == "locaux", "NUM_DAU"].nunique())

        annuaire_url = (
            f"https://annuaire-entreprises.data.gouv.fr/entreprise/{siren}"
            if pd.notna(siren)
            else pd.NA
        )

        rows.append(
            {
                "entity_key": str(entity_key),
                "siren": siren,
                "denom_sitadel": _first_non_null(grp["DENOM_DEM"]),
                "ape_sitadel": _first_non_null(grp["APE_DEM"]),
                "cj_sitadel": _first_non_null(grp["CJ_DEM"]),
                "codpost_dem": _first_non_null(grp["CODPOST_DEM"]),
                "localite_dem": _first_non_null(grp["LOCALITE_DEM"]),
                "nb_permits_unique": int(len(unique_daus)),
                "nb_permits_logements": n_log,
                "nb_permits_locaux": n_loc,
                "first_auth_year": int(unique_daus["auth_year"].min())
                if unique_daus["auth_year"].notna().any()
                else pd.NA,
                "last_auth_year": int(unique_daus["auth_year"].max())
                if unique_daus["auth_year"].notna().any()
                else pd.NA,
                "total_surf_hab_creee": float(grp.loc[grp["source_table"] == "logements", "SURF_HAB_CREEE"].fillna(0).sum()),
                "total_surf_loc_creee": float(grp.loc[grp["source_table"] == "locaux", "SURF_LOC_CREEE"].fillna(0).sum()),
                "total_surf_pub_creee": float(grp.loc[grp["source_table"] == "locaux", "SURF_PUB_CREEE"].fillna(0).sum()),
                "total_lgt_crees": int(grp.loc[grp["source_table"] == "logements", "NB_LGT_TOT_CREES"].fillna(0).sum()),
                "total_lgt_social": int(grp.loc[grp["source_table"] == "logements", "NB_LGT_PRET_LOC_SOCIAL"].fillna(0).sum()),
                "nb_medicosocial_projects": int(
                    grp.groupby("NUM_DAU")["is_medicosocial_project"].any().sum()
                ),
                "nb_autorise_without_doc": int(
                    (unique_daus["ETAT_DAU"] == "2").sum()
                ),
                "nb_commence": int((unique_daus["ETAT_DAU"] == "5").sum()),
                "nb_termine": int((unique_daus["ETAT_DAU"] == "6").sum()),
                "nb_annule": int((unique_daus["ETAT_DAU"] == "4").sum()),
                "sitadel_source_url": dataset_url,
                "annuaire_source_url": annuaire_url,
            }
        )

    entities = pd.DataFrame(rows)
    entities = entities.sort_values(
        by=["nb_permits_unique", "total_surf_loc_creee", "total_surf_hab_creee"],
        ascending=[False, False, False],
    ).reset_index(drop=True)
    return entities


def compute_profile_stats(
    silver_df: pd.DataFrame,
    entities_df: pd.DataFrame,
    funnel: dict[str, Any],
) -> dict[str, Any]:
    """Compute transparent data-quality diagnostics for Yvelines Silver tables."""
    unique_daus = silver_df.drop_duplicates(subset=["NUM_DAU"])
    n_permits = len(unique_daus)

    def _pct_missing(col: str) -> float:
        if n_permits == 0:
            return 0.0
        return round(float(unique_daus[col].isna().mean() * 100), 2)

    year_counts = {
        str(int(k)): int(v)
        for k, v in unique_daus["auth_year"].dropna().value_counts().sort_index().items()
    }
    etat_counts = {
        str(k): int(v)
        for k, v in unique_daus["etat_label"].value_counts(dropna=False).items()
    }
    top_cj = {
        str(k): int(v)
        for k, v in entities_df["cj_sitadel"].value_counts(dropna=False).head(15).items()
    }
    top_ape = {
        str(k): int(v)
        for k, v in entities_df["ape_sitadel"].value_counts(dropna=False).head(15).items()
    }

    return {
        "funnel": funnel,
        "unique_entities_count": int(len(entities_df)),
        "entities_with_1_permit": int((entities_df["nb_permits_unique"] == 1).sum()),
        "entities_with_2_to_4_permits": int(
            ((entities_df["nb_permits_unique"] >= 2) & (entities_df["nb_permits_unique"] <= 4)).sum()
        ),
        "entities_with_5_plus_permits": int((entities_df["nb_permits_unique"] >= 5).sum()),
        "medicosocial_flagged_permits": int(
            silver_df.groupby("NUM_DAU")["is_medicosocial_project"].any().sum()
        ),
        "medicosocial_flagged_entities": int((entities_df["nb_medicosocial_projects"] > 0).sum()),
        "auth_year_distribution": year_counts,
        "etat_dau_distribution": etat_counts,
        "missing_rates_pct_on_unique_permits": {
            "DATE_REELLE_DOC": _pct_missing("DATE_REELLE_DOC"),
            "DATE_REELLE_DAACT": _pct_missing("DATE_REELLE_DAACT"),
            "SIREN_DEM": _pct_missing("SIREN_DEM"),
            "APE_DEM": _pct_missing("APE_DEM"),
            "CJ_DEM": _pct_missing("CJ_DEM"),
            "SUPERFICIE_TERRAIN": _pct_missing("SUPERFICIE_TERRAIN"),
        },
        "top_15_cj_on_unique_entities": top_cj,
        "top_15_ape_on_unique_entities": top_ape,
    }


def save_silver_outputs(
    silver_df: pd.DataFrame,
    entities_df: pd.DataFrame,
    profile: dict[str, Any],
    settings: Settings,
    paths: ProjectPaths,
) -> tuple[Path, Path, Path]:
    """Persist canonical Silver Parquet tables, human-readable CSV views, and JSON profile."""
    dep = settings.scope.department
    permits_path = paths.silver_dir / f"sitadel_{dep}_pc_pm.parquet"
    entities_path = paths.silver_dir / f"entities_{dep}_unique.parquet"
    profile_path = paths.silver_dir / f"silver_profile_{dep}.json"

    silver_df.to_parquet(permits_path, index=False)
    entities_df.to_parquet(entities_path, index=False)

    # Human-readable CSV copies for quick inspection in VS Code / Excel
    views_dir = paths.silver_dir / "views"
    views_dir.mkdir(parents=True, exist_ok=True)
    silver_df.to_csv(views_dir / f"sitadel_{dep}_pc_pm.csv", index=False, encoding="utf-8")
    entities_df.to_csv(views_dir / f"entities_{dep}_unique.csv", index=False, encoding="utf-8")

    profile_path.write_text(
        json.dumps(profile, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return permits_path, entities_path, profile_path
