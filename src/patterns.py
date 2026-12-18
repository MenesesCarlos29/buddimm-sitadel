"""Step 5 business patterns & visual reports for Buddimm on Yvelines (78) Gold tables.

Produces 6 actionable CSV tables in `data/gold/insights/`, a structured KPI JSON summary,
and 3 clean publication-grade charts in `reports/figures/`.
"""

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.config import ProjectPaths, Settings
from src.rules import (
    FAMILY_ASSOC_ESS_AUTRE,
    FAMILY_ASSOC_MEDICOSOCIAL,
    FAMILY_BAILLEUR_SOCIAL,
    FAMILY_ENTREPRISE,
    FAMILY_NON_DETERMINE,
    FAMILY_PROMOTEUR,
    FAMILY_PUBLIC,
    FAMILY_SANTE_PUBLIC_PRIVE,
)

BUDDIMM_CORE_FAMILIES = [
    FAMILY_ASSOC_MEDICOSOCIAL,
    FAMILY_ASSOC_ESS_AUTRE,
    FAMILY_BAILLEUR_SOCIAL,
]

BUDDIMM_ASSOC_FAMILIES = [
    FAMILY_ASSOC_MEDICOSOCIAL,
    FAMILY_ASSOC_ESS_AUTRE,
]

SHORT_FAMILY_LABELS: dict[str, str] = {
    FAMILY_ASSOC_MEDICOSOCIAL: "Assoc. / Fond. Médico-social",
    FAMILY_ASSOC_ESS_AUTRE: "Assoc. / Fond. / ESS (Autre)",
    FAMILY_BAILLEUR_SOCIAL: "Bailleur social (HLM/OPH/ESH)",
    FAMILY_SANTE_PUBLIC_PRIVE: "Santé / Médico-social (Pub./Priv.)",
    FAMILY_PUBLIC: "Collectivité / Secteur public",
    FAMILY_PROMOTEUR: "Promoteur / Constructeur immo.",
    FAMILY_ENTREPRISE: "Entreprise (Comm./Ind./Serv.)",
    FAMILY_NON_DETERMINE: "Non déterminé (SCI / ambigu)",
}

PALETTE_NAVY = "#1B365D"
PALETTE_TEAL = "#1F8A70"
PALETTE_AMBER = "#E69F00"
PALETTE_CORAL = "#C85A32"
PALETTE_SLATE = "#7F8C8D"
PALETTE_BLUE = "#3B6FA0"


def _family_color(family: str) -> str:
    if family == FAMILY_ASSOC_MEDICOSOCIAL:
        return PALETTE_TEAL
    if family == FAMILY_ASSOC_ESS_AUTRE:
        return "#43AA8B"
    if family == FAMILY_BAILLEUR_SOCIAL:
        return PALETTE_AMBER
    if family == FAMILY_SANTE_PUBLIC_PRIVE:
        return PALETTE_CORAL
    if family == FAMILY_NON_DETERMINE:
        return PALETTE_SLATE
    if family == FAMILY_PUBLIC:
        return PALETTE_BLUE
    return PALETTE_NAVY


def compute_family_summary(
    entities_df: pd.DataFrame, permits_df: pd.DataFrame
) -> pd.DataFrame:
    """Pattern 1: Entities, permits, created floor areas, and occasional-builder ratio per family."""
    ent_agg = (
        entities_df.groupby("family", dropna=False)
        .agg(
            nb_entities=("entity_key", "count"),
            entities_1_permit=("nb_permits_unique", lambda s: int((s == 1).sum())),
            entities_2_to_4=("nb_permits_unique", lambda s: int(((s >= 2) & (s <= 4)).sum())),
            entities_5_plus=("nb_permits_unique", lambda s: int((s >= 5).sum())),
            entities_with_ms_flag=("nb_medicosocial_projects", lambda s: int((s > 0).sum())),
        )
        .reset_index()
    )

    perm_agg = (
        permits_df.groupby("family", dropna=False)
        .agg(
            nb_permits=("NUM_DAU", "count"),
            nb_medicosocial_permits=("is_medicosocial_project", lambda s: int(s.sum())),
            total_surf_hab_m2=("SURF_HAB_CREEE", lambda s: round(float(s.fillna(0).sum()), 1)),
            total_surf_loc_m2=("SURF_LOC_CREEE", lambda s: round(float(s.fillna(0).sum()), 1)),
            total_lgt_crees=("NB_LGT_TOT_CREES", lambda s: int(s.fillna(0).sum())),
            total_lgt_social=("NB_LGT_PRET_LOC_SOCIAL", lambda s: int(s.fillna(0).sum())),
            nb_recent_2022_2026=("auth_year", lambda s: int((s.fillna(0) >= 2022).sum())),
        )
        .reset_index()
    )

    merged = ent_agg.merge(perm_agg, on="family", how="outer").fillna(0)
    total_ent = max(int(merged["nb_entities"].sum()), 1)
    total_perm = max(int(merged["nb_permits"].sum()), 1)

    merged["pct_entities"] = (merged["nb_entities"] / total_ent * 100).round(1)
    merged["pct_permits"] = (merged["nb_permits"] / total_perm * 100).round(1)
    merged["avg_permits_per_entity"] = (
        merged["nb_permits"] / merged["nb_entities"].clip(lower=1)
    ).round(2)
    merged["pct_occasional_1_permit"] = (
        merged["entities_1_permit"] / merged["nb_entities"].clip(lower=1) * 100
    ).round(1)

    int_cols = [
        "nb_entities",
        "entities_1_permit",
        "entities_2_to_4",
        "entities_5_plus",
        "entities_with_ms_flag",
        "nb_permits",
        "nb_medicosocial_permits",
        "total_lgt_crees",
        "total_lgt_social",
        "nb_recent_2022_2026",
    ]
    for col in int_cols:
        merged[col] = merged[col].astype(int)

    return merged.sort_values("nb_entities", ascending=False).reset_index(drop=True)


def compute_buddimm_shortlist(permits_df: pd.DataFrame) -> pd.DataFrame:
    """Pattern 3: Recent (2022-2026) non-cancelled projects of Buddimm target associations/ESS."""
    mask_recent = permits_df["auth_year"].fillna(0) >= 2022
    mask_active = permits_df["ETAT_DAU"] != "4"  # Exclude cancelled permits
    mask_target = permits_df["family"].isin(BUDDIMM_ASSOC_FAMILIES) | (
        permits_df["is_medicosocial_project"]
        & permits_df["family"].isin([FAMILY_SANTE_PUBLIC_PRIVE, FAMILY_NON_DETERMINE])
    )

    sub = permits_df.loc[mask_recent & mask_active & mask_target].copy()
    sub["total_surf_creee_m2"] = (
        sub["SURF_HAB_CREEE"].fillna(0) + sub["SURF_LOC_CREEE"].fillna(0)
    ).round(1)
    sub["is_occasional_builder"] = sub["nb_permits_unique"].fillna(0) <= 2

    cols = [
        "NUM_DAU",
        "auth_year",
        "DATE_REELLE_AUTORISATION",
        "DENOM_DEM",
        "SIREN_DEM",
        "family",
        "confidence",
        "ADR_LOCALITE_TER",
        "ADR_CODPOST_TER",
        "etat_label",
        "permit_scope",
        "is_medicosocial_project",
        "total_surf_creee_m2",
        "SURF_HAB_CREEE",
        "SURF_LOC_CREEE",
        "NB_LGT_TOT_CREES",
        "nb_permits_unique",
        "is_occasional_builder",
        "api_est_ess",
        "api_identifiant_association",
        "api_tranche_effectif_label",
        "source_url",
    ]
    available = [c for c in cols if c in sub.columns]
    # Prioritize associations/ESS first, then most recent and largest projects
    sub["_prio"] = sub["family"].map(
        {
            FAMILY_ASSOC_MEDICOSOCIAL: 1,
            FAMILY_ASSOC_ESS_AUTRE: 2,
            FAMILY_SANTE_PUBLIC_PRIVE: 3,
            FAMILY_NON_DETERMINE: 4,
        }
    ).fillna(9)

    sub = sub.sort_values(
        by=["_prio", "auth_year", "total_surf_creee_m2"],
        ascending=[True, False, False],
    )
    return sub[available].reset_index(drop=True)


def compute_authorized_no_doc_signals(permits_df: pd.DataFrame) -> pd.DataFrame:
    """Pattern 4: 2022-2024 Association/ESS permits still `Autorise` with no DOC filed.

    Methodological caveat: Sitadel itself warns of DOC under-reporting (~15% nationally,
    and 41.8% missing across all Yvelines 78 PC legal-entity permits). Therefore this table
    is an indicative prospecting signal to verify manually, never proof of a stalled project.
    """
    mask = (
        permits_df["family"].isin(BUDDIMM_ASSOC_FAMILIES)
        & permits_df["auth_year"].isin([2022, 2023, 2024])
        & (permits_df["ETAT_DAU"] == "2")
        & permits_df["DATE_REELLE_DOC"].isna()
    )
    sub = permits_df.loc[mask].copy()
    sub["total_surf_creee_m2"] = (
        sub["SURF_HAB_CREEE"].fillna(0) + sub["SURF_LOC_CREEE"].fillna(0)
    ).round(1)
    sub["caveat_note"] = (
        "Signal a verifier : DOC potentiellement non transmise a Sitadel (sous-declaration connue)."
    )
    cols = [
        "NUM_DAU",
        "auth_year",
        "DATE_REELLE_AUTORISATION",
        "DENOM_DEM",
        "SIREN_DEM",
        "family",
        "ADR_LOCALITE_TER",
        "etat_label",
        "is_medicosocial_project",
        "total_surf_creee_m2",
        "nb_permits_unique",
        "api_tranche_effectif_label",
        "source_url",
        "caveat_note",
    ]
    available = [c for c in cols if c in sub.columns]
    return sub[available].sort_values(
        by=["auth_year", "total_surf_creee_m2"], ascending=[False, False]
    ).reset_index(drop=True)


def compute_commune_hotspots(permits_df: pd.DataFrame) -> pd.DataFrame:
    """Pattern 5: Top Yvelines (78) communes by Association/ESS and medico-social permit volume."""
    mask = permits_df["family"].isin(BUDDIMM_ASSOC_FAMILIES) | permits_df["is_medicosocial_project"]
    sub = permits_df.loc[mask].copy()
    sub["commune_norm"] = (
        sub["ADR_LOCALITE_TER"]
        .astype("string")
        .fillna("NON RENSEIGNEE")
        .str.strip()
        .str.upper()
        .str.replace(r"\s+", " ", regex=True)
    )
    sub["total_surf_creee_m2"] = (
        sub["SURF_HAB_CREEE"].fillna(0) + sub["SURF_LOC_CREEE"].fillna(0)
    )

    agg = (
        sub.groupby("commune_norm", dropna=False)
        .agg(
            nb_target_permits=("NUM_DAU", "count"),
            nb_medicosocial_permits=("is_medicosocial_project", lambda s: int(s.sum())),
            nb_assoc_ess_permits=("family", lambda s: int(s.isin(BUDDIMM_ASSOC_FAMILIES).sum())),
            nb_unique_entities=("entity_key", "nunique"),
            nb_recent_2022_2026=("auth_year", lambda s: int((s.fillna(0) >= 2022).sum())),
            total_surf_creee_m2=("total_surf_creee_m2", lambda s: round(float(s.sum()), 1)),
        )
        .reset_index()
        .sort_values(by=["nb_target_permits", "total_surf_creee_m2"], ascending=[False, False])
        .reset_index(drop=True)
    )
    return agg


def compute_hidden_medicosocial_entities(entities_df: pd.DataFrame) -> pd.DataFrame:
    """Pattern 6: Medico-social/health buildings carried by non-association entities (SCIs, groups, etc.)."""
    mask = (entities_df["nb_medicosocial_projects"] > 0) & (
        ~entities_df["family"].isin([FAMILY_ASSOC_MEDICOSOCIAL, FAMILY_PUBLIC])
    )
    sub = entities_df.loc[mask].copy()
    cols = [
        "siren",
        "denom_sitadel",
        "cj_sitadel",
        "ape_sitadel",
        "family",
        "confidence",
        "classification_layer",
        "nb_permits_unique",
        "nb_medicosocial_projects",
        "last_auth_year",
        "total_surf_hab_creee",
        "total_surf_loc_creee",
        "api_tranche_effectif_label",
        "source_url",
    ]
    available = [c for c in cols if c in sub.columns]
    return sub[available].sort_values(
        by=["nb_medicosocial_projects", "last_auth_year", "total_surf_loc_creee"],
        ascending=[False, False, False],
    ).reset_index(drop=True)


def _setup_mpl_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "axes.edgecolor": "#CCCCCC",
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "grid.color": "#E5E7EB",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
        }
    )


def plot_family_distribution(family_df: pd.DataFrame, out_path: Path) -> None:
    """Chart 1: Entities vs Permits distribution across the 8 canonical families."""
    _setup_mpl_style()
    df = family_df.sort_values("nb_entities", ascending=True).copy()
    labels = [SHORT_FAMILY_LABELS.get(f, f) for f in df["family"]]
    colors = [_family_color(f) for f in df["family"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), sharey=True)
    fig.patch.set_facecolor("white")

    # Left: Entities
    bars1 = ax1.barh(labels, df["nb_entities"], color=colors, height=0.65)
    ax1.set_title("Personnes morales uniques (n = 3 849)", fontsize=11.5, fontweight="bold", color=PALETTE_NAVY, pad=10)
    ax1.set_xlabel("Nombre d'entités (SIREN uniques)", fontsize=9.5)
    ax1.set_xlim(0, df["nb_entities"].max() * 1.24)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    for bar, (_, row) in zip(bars1, df.iterrows()):
        ax1.text(
            bar.get_width() + 25,
            bar.get_y() + bar.get_height() / 2,
            f"{int(row['nb_entities']):,} ({row['pct_entities']:.1f}%)".replace(",", " "),
            va="center",
            fontsize=8.8,
            color="#222222",
        )

    # Right: Permits
    bars2 = ax2.barh(labels, df["nb_permits"], color=colors, height=0.65, alpha=0.92)
    ax2.set_title("Permis de construire uniques (n = 6 579)", fontsize=11.5, fontweight="bold", color=PALETTE_NAVY, pad=10)
    ax2.set_xlabel("Nombre de permis (NUM_DAU uniques)", fontsize=9.5)
    ax2.set_xlim(0, df["nb_permits"].max() * 1.24)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for bar, (_, row) in zip(bars2, df.iterrows()):
        ax2.text(
            bar.get_width() + 30,
            bar.get_y() + bar.get_height() / 2,
            f"{int(row['nb_permits']):,} ({row['pct_permits']:.1f}%)".replace(",", " "),
            va="center",
            fontsize=8.8,
            color="#222222",
        )

    fig.suptitle(
        "Sitadel Yvelines (78) — Répartition des personnes morales et des permis par famille",
        fontsize=13,
        fontweight="bold",
        color=PALETTE_NAVY,
        y=0.98,
    )
    fig.text(
        0.5,
        0.01,
        "Source : SDES Sitadel (PC personnes morales, dép. 78, 2013–2026) enrichi via Annuaire des Entreprises. Vert/Ambre = cœur de cible Buddimm.",
        ha="center",
        fontsize=8.2,
        color="#555555",
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_buddimm_patterns(
    family_df: pd.DataFrame, permits_df: pd.DataFrame, out_path: Path
) -> None:
    """Chart 2: Occasional-builder ratio per family + who actually files medico-social permits."""
    _setup_mpl_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2))
    fig.patch.set_facecolor("white")

    # Left: % of entities with ONLY 1 permit (occasional builders needing external real-estate support)
    f_occ = family_df.sort_values("pct_occasional_1_permit", ascending=True).copy()
    labels_left = [SHORT_FAMILY_LABELS.get(f, f) for f in f_occ["family"]]
    colors_left = [_family_color(f) for f in f_occ["family"]]

    bars1 = ax1.barh(labels_left, f_occ["pct_occasional_1_permit"], color=colors_left, height=0.65)
    ax1.set_title(
        "Part d'acteurs ponctuels (1 seul PC sur la période)",
        fontsize=11,
        fontweight="bold",
        color=PALETTE_NAVY,
        pad=10,
    )
    ax1.set_xlabel("% d'entités n'ayant déposé qu'un seul PC", fontsize=9.5)
    ax1.set_xlim(0, 128)
    ax1.set_xticks([0, 20, 40, 60, 80, 100])
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    for bar, (_, row) in zip(bars1, f_occ.iterrows()):
        ax1.text(
            bar.get_width() + 1.5,
            bar.get_y() + bar.get_height() / 2,
            f"{row['pct_occasional_1_permit']:.1f}% (moy. {row['avg_permits_per_entity']:.1f} PC)",
            va="center",
            fontsize=8.4,
            color="#222222",
        )

    # Right: Who carries the 391 medico-social / health flagged permits?
    ms_permits = permits_df[permits_df["is_medicosocial_project"]].copy()
    ms_counts = ms_permits["family"].value_counts().sort_values(ascending=True)
    labels_right = [SHORT_FAMILY_LABELS.get(f, f) for f in ms_counts.index]
    colors_right = [_family_color(f) for f in ms_counts.index]
    total_ms = max(int(ms_counts.sum()), 1)

    bars2 = ax2.barh(labels_right, ms_counts.values, color=colors_right, height=0.65)
    ax2.set_title(
        f"Qui porte les {total_ms} PC médico-sociaux / santé ?",
        fontsize=10.6,
        fontweight="bold",
        color=PALETTE_NAVY,
        pad=10,
    )
    ax2.set_xlabel("Nombre de permis (signal bâtiment Sitadel)", fontsize=9.5)
    ax2.set_xlim(0, ms_counts.max() * 1.28)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for bar, val in zip(bars2, ms_counts.values):
        pct = val / total_ms * 100
        ax2.text(
            bar.get_width() + 2,
            bar.get_y() + bar.get_height() / 2,
            f"{int(val)} ({pct:.1f}%)",
            va="center",
            fontsize=8.6,
            color="#222222",
        )

    fig.suptitle(
        "Patterns métier Buddimm — Construction occasionnelle vs acteurs portant le médico-social",
        fontsize=12.8,
        fontweight="bold",
        color=PALETTE_NAVY,
        y=0.98,
    )
    fig.text(
        0.5,
        0.01,
        "Lecture : les associations construisent rarement (besoin d'externalisation), et une part majeure des bâtiments médico-sociaux est portée hors statut associatif.",
        ha="center",
        fontsize=8.2,
        color="#555555",
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_timeline_and_hotspots(
    permits_df: pd.DataFrame, hotspots_df: pd.DataFrame, out_path: Path
) -> None:
    """Chart 3: Annual trend of Buddimm core permits + Top 10 Yvelines communes."""
    _setup_mpl_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.0))
    fig.patch.set_facecolor("white")

    # Left: Annual stacked bar chart (2015-2026) for Buddimm core target families
    sub = permits_df[
        permits_df["family"].isin(BUDDIMM_CORE_FAMILIES)
        & (permits_df["auth_year"].fillna(0) >= 2015)
        & (permits_df["auth_year"].fillna(0) <= 2026)
    ].copy()
    pivot = (
        sub.pivot_table(
            index="auth_year", columns="family", values="NUM_DAU", aggfunc="count", fill_value=0
        )
        .reindex(range(2015, 2027), fill_value=0)
    )
    years = [str(y) for y in pivot.index]
    bottom = pd.Series(0, index=pivot.index)

    series_spec = [
        (FAMILY_ASSOC_MEDICOSOCIAL, "Assoc. Médico-social & Santé", PALETTE_TEAL),
        (FAMILY_ASSOC_ESS_AUTRE, "Assoc. / Fond. / ESS (Autre)", "#43AA8B"),
        (FAMILY_BAILLEUR_SOCIAL, "Bailleur social (HLM/OPH/ESH)", PALETTE_AMBER),
    ]
    for col, label, color in series_spec:
        vals = pivot[col] if col in pivot.columns else pd.Series(0, index=pivot.index)
        ax1.bar(years, vals, bottom=bottom, label=label, color=color, width=0.68)
        bottom = bottom + vals

    ax1.set_title(
        "Dynamique annuelle des PC — Cœur de cible Buddimm (78)",
        fontsize=11,
        fontweight="bold",
        color=PALETTE_NAVY,
        pad=10,
    )
    ax1.set_ylabel("Permis autorisés (NUM_DAU uniques)", fontsize=9.5)
    ax1.tick_params(axis="x", rotation=45, labelsize=8.5)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#DDDDDD", fontsize=8.3, loc="upper left")

    # Right: Top 10 communes in Yvelines for target / medico-social permits
    top10 = hotspots_df[hotspots_df["commune_norm"] != "NON RENSEIGNEE"].head(10).iloc[::-1]
    bars2 = ax2.barh(top10["commune_norm"], top10["nb_target_permits"], color=PALETTE_NAVY, height=0.65)
    ax2.set_title(
        "Top 10 communes (78) — PC associatifs/ESS & médico-sociaux",
        fontsize=11,
        fontweight="bold",
        color=PALETTE_NAVY,
        pad=10,
    )
    ax2.set_xlabel("Nombre de permis (2013–2026)", fontsize=9.5)
    ax2.set_xlim(0, top10["nb_target_permits"].max() * 1.26)
    ax2.tick_params(axis="y", labelsize=8.5)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    for bar, (_, row) in zip(bars2, top10.iterrows()):
        ax2.text(
            bar.get_width() + 0.6,
            bar.get_y() + bar.get_height() / 2,
            f"{int(row['nb_target_permits'])} ({int(row['nb_recent_2022_2026'])} récents)",
            va="center",
            fontsize=8.3,
            color="#222222",
        )

    fig.suptitle(
        "Territoire Yvelines (78) — Flux annuel cible et pôles communaux prioritaires",
        fontsize=12.8,
        fontweight="bold",
        color=PALETTE_NAVY,
        y=0.98,
    )
    fig.text(
        0.5,
        0.01,
        "Note : l'année 2026 est partielle à date d'extraction. « Récents » = permis autorisés entre 2022 et 2026.",
        ha="center",
        fontsize=8.2,
        color="#555555",
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.93])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def generate_all_patterns(
    entities_df: pd.DataFrame,
    permits_df: pd.DataFrame,
    settings: Settings,
    paths: ProjectPaths,
) -> dict[str, Any]:
    """Compute all 6 insight tables, generate 3 PNG figures, and persist KPI summary JSON."""
    dep = settings.scope.department
    insights_dir = paths.gold_dir / "insights"
    figures_dir = paths.reports_dir / "figures"
    insights_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    family_summary = compute_family_summary(entities_df, permits_df)
    shortlist = compute_buddimm_shortlist(permits_df)
    no_doc_signals = compute_authorized_no_doc_signals(permits_df)
    hotspots = compute_commune_hotspots(permits_df)
    hidden_ms = compute_hidden_medicosocial_entities(entities_df)

    # Save CSV tables
    family_summary.to_csv(insights_dir / "01_family_summary.csv", index=False, encoding="utf-8")
    family_summary[
        [
            "family",
            "nb_entities",
            "entities_1_permit",
            "entities_2_to_4",
            "entities_5_plus",
            "avg_permits_per_entity",
            "pct_occasional_1_permit",
        ]
    ].to_csv(insights_dir / "02_recurrence_by_family.csv", index=False, encoding="utf-8")
    shortlist.to_csv(
        insights_dir / "03_buddimm_target_shortlist_2022_2026.csv", index=False, encoding="utf-8"
    )
    no_doc_signals.to_csv(
        insights_dir / "04_authorized_no_doc_signals_2022_2024.csv", index=False, encoding="utf-8"
    )
    hotspots.to_csv(insights_dir / "05_yvelines_commune_hotspots.csv", index=False, encoding="utf-8")
    hidden_ms.to_csv(
        insights_dir / "06_hidden_medicosocial_in_non_assoc.csv", index=False, encoding="utf-8"
    )

    # Generate 3 visual reports
    plot_family_distribution(family_summary, figures_dir / "01_repartition_familles_yvelines.png")
    plot_buddimm_patterns(
        family_summary, permits_df, figures_dir / "02_cible_buddimm_frequence_effectifs.png"
    )
    plot_timeline_and_hotspots(
        permits_df, hotspots, figures_dir / "03_dynamique_et_hotspots_yvelines.png"
    )

    # Headcount distribution among Buddimm target associations/ESS
    assoc_ent = entities_df[entities_df["family"].isin(BUDDIMM_ASSOC_FAMILIES)]
    eff_dist = (
        assoc_ent["api_tranche_effectif_label"]
        .fillna("Inconnu")
        .value_counts()
        .to_dict()
    )

    # Medico-social breakdown by family
    ms_by_family = (
        permits_df[permits_df["is_medicosocial_project"]]["family"]
        .value_counts()
        .to_dict()
    )

    # Headline KPI dictionary for README & 2-page note
    def _row_stat(fam: str, col: str) -> Any:
        m = family_summary[family_summary["family"] == fam]
        return m.iloc[0][col].item() if not m.empty else 0

    kpis: dict[str, Any] = {
        "department": dep,
        "total_entities": int(len(entities_df)),
        "total_permits": int(len(permits_df)),
        "buddimm_assoc_medicosocial_entities": _row_stat(FAMILY_ASSOC_MEDICOSOCIAL, "nb_entities"),
        "buddimm_assoc_medicosocial_permits": _row_stat(FAMILY_ASSOC_MEDICOSOCIAL, "nb_permits"),
        "buddimm_assoc_medicosocial_pct_1_permit": _row_stat(
            FAMILY_ASSOC_MEDICOSOCIAL, "pct_occasional_1_permit"
        ),
        "buddimm_assoc_ess_autre_entities": _row_stat(FAMILY_ASSOC_ESS_AUTRE, "nb_entities"),
        "buddimm_assoc_ess_autre_permits": _row_stat(FAMILY_ASSOC_ESS_AUTRE, "nb_permits"),
        "buddimm_assoc_ess_autre_pct_1_permit": _row_stat(
            FAMILY_ASSOC_ESS_AUTRE, "pct_occasional_1_permit"
        ),
        "buddimm_bailleur_entities": _row_stat(FAMILY_BAILLEUR_SOCIAL, "nb_entities"),
        "buddimm_bailleur_permits": _row_stat(FAMILY_BAILLEUR_SOCIAL, "nb_permits"),
        "buddimm_bailleur_avg_permits": _row_stat(FAMILY_BAILLEUR_SOCIAL, "avg_permits_per_entity"),
        "buddimm_bailleur_pct_1_permit": _row_stat(
            FAMILY_BAILLEUR_SOCIAL, "pct_occasional_1_permit"
        ),
        "non_determine_entities": _row_stat(FAMILY_NON_DETERMINE, "nb_entities"),
        "non_determine_pct_entities": _row_stat(FAMILY_NON_DETERMINE, "pct_entities"),
        "non_determine_pct_permits": _row_stat(FAMILY_NON_DETERMINE, "pct_permits"),
        "shortlist_2022_2026_permits": int(len(shortlist)),
        "shortlist_2022_2026_assoc_only_permits": int(
            shortlist["family"].isin(BUDDIMM_ASSOC_FAMILIES).sum()
        ),
        "authorized_no_doc_2022_2024_assoc_permits": int(len(no_doc_signals)),
        "medicosocial_permits_total": int(permits_df["is_medicosocial_project"].sum()),
        "medicosocial_permits_by_family": {str(k): int(v) for k, v in ms_by_family.items()},
        "hidden_medicosocial_non_assoc_entities": int(len(hidden_ms)),
        "assoc_ess_effectif_distribution": {str(k): int(v) for k, v in eff_dist.items()},
        "top_10_communes": hotspots.head(10).to_dict(orient="records"),
    }

    kpi_path = insights_dir / f"insights_summary_{dep}.json"
    kpi_path.write_text(json.dumps(kpis, indent=2, ensure_ascii=False), encoding="utf-8")
    return kpis
