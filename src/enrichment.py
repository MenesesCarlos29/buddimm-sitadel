"""Layer 2 enrichment: polite, cached queries to the official French Annuaire des Entreprises API.

Privacy rule: natural-person fields (e.g. `dirigeants`) are explicitly discarded and never stored.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time
from typing import Any

import httpx
import pandas as pd

from src.config import ProjectPaths, Settings

USER_AGENT = "buddimm-sitadel-case-study/0.1 (public open-data qualification)"
# Official API allows up to 7 req/s; we stay politely below 4 req/s.
REQUEST_DELAY_SECONDS = 0.25

EFFECTIF_LABELS: dict[str, str] = {
    "NN": "Non employeur / inconnu",
    "00": "0 salarie",
    "01": "1-2 salaries",
    "02": "3-5 salaries",
    "03": "6-9 salaries",
    "11": "10-19 salaries",
    "12": "20-49 salaries",
    "21": "50-99 salaries",
    "22": "100-199 salaries",
    "31": "200-249 salaries",
    "32": "250-499 salaries",
    "41": "500-999 salaries",
    "42": "1000-1999 salaries",
    "51": "2000-4999 salaries",
    "52": "5000-9999 salaries",
    "53": "10000+ salaries",
}

SOCIAL_HEALTH_NAME_RE = re.compile(
    r"\b(?:HLM|OPH|ESH|HABITAT|LOGEMENT|LOYER\s+MODERE|SOLIDAR|DEPENDANCE|"
    r"ASSOCIATION|FONDATION|CONGREGATION|DIOCES|PAROISS|FRANCISCAIN|"
    r"EHPAD|SENIOR|AGEES|HANDICAP|AUTISM|APEI|APAJH|ADAPEI|UNAPEI|"
    r"CLINIC|CLINIQUE|HOPITAL|SANTE|MEDICAL|MEDICO|SOIN|ASCLEPIA|"
    r"FOYER|CRECHE|ENFANCE|MUTUELLE|CROIX\s+ROUGE|EMMAUS|SECOURS|"
    r"KORIAN|ORPEA|DOMUSVI|COLISEE|EMEIS|ADOMA|COALLIA|AFTAM)\b",
    re.IGNORECASE,
)

HLM_CJ_CODES = {"4110", "5546", "5547", "5548", "5646", "5647", "5648", "7381"}


def select_priority_sirens(entities_df: pd.DataFrame) -> list[str]:
    """Select high-value legal entities for polite official-API enrichment.

    Focuses on Buddimm's core domain (associations, medico-social/health buildings,
    social housing, and ambiguous entities with social/health signals or major public/local projects)
    instead of flooding the API with thousands of unrelated private companies.
    """
    cj = entities_df["cj_sitadel"].astype("string").fillna("")
    ape = entities_df["ape_sitadel"].astype("string").fillna("")
    denom = entities_df["denom_sitadel"].astype("string").fillna("")

    mask_assoc_fond = cj.str.startswith(("92", "93"))
    mask_health_ape = ape.str.startswith(("86.", "87.", "88."))
    mask_ms_building = entities_df["nb_medicosocial_projects"] > 0
    mask_hlm_candidate = cj.isin(HLM_CJ_CODES) | (
        (ape == "68.20A") & (entities_df["total_lgt_social"] > 0)
    )
    mask_name_signal = denom.str.contains(SOCIAL_HEALTH_NAME_RE, na=False)

    # Also include ambiguous SCI/holdings with recent significant non-residential projects
    mask_recent_big_sci = (
        cj.isin(["6540", "6599"])
        & (entities_df["last_auth_year"].fillna(0) >= 2023)
        & (entities_df["total_surf_loc_creee"] >= 1000)
    )

    priority_mask = (
        mask_assoc_fond
        | mask_health_ape
        | mask_ms_building
        | mask_hlm_candidate
        | mask_name_signal
        | mask_recent_big_sci
    )

    sirens = (
        entities_df.loc[priority_mask, "siren"]
        .dropna()
        .astype(str)
        .drop_duplicates()
        .tolist()
    )
    return sirens


def _parse_api_record(siren: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Extract ONLY legal-entity fields (explicitly excluding `dirigeants` / personal names)."""
    results = payload.get("results") or []
    match = next((r for r in results if str(r.get("siren", "")) == siren), None)
    if match is None and results:
        match = results[0]

    source_url = f"https://annuaire-entreprises.data.gouv.fr/entreprise/{siren}"
    if not match:
        return {
            "siren": siren,
            "api_found": False,
            "api_source_url": source_url,
            "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
        }

    complements = match.get("complements") or {}
    eff_code = match.get("tranche_effectif_salarie")
    return {
        "siren": siren,
        "api_found": True,
        "api_nom_complet": match.get("nom_complet"),
        "api_nature_juridique": match.get("nature_juridique"),
        "api_activite_principale": match.get("activite_principale"),
        "api_etat_administratif": match.get("etat_administratif"),
        "api_categorie_entreprise": match.get("categorie_entreprise"),
        "api_tranche_effectif_code": eff_code,
        "api_tranche_effectif_label": EFFECTIF_LABELS.get(str(eff_code), "Inconnu"),
        "api_est_ess": bool(complements.get("est_ess")),
        "api_est_association": bool(complements.get("est_association")),
        "api_identifiant_association": complements.get("identifiant_association"),
        "api_est_service_public": bool(complements.get("est_service_public")),
        "api_est_siae": bool(complements.get("est_siae")),
        "api_est_organisme_formation": bool(complements.get("est_organisme_formation")),
        "api_source_url": source_url,
        "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def enrich_sirens_via_api(
    sirens: list[str],
    settings: Settings,
    paths: ProjectPaths,
) -> dict[str, dict[str, Any]]:
    """Query the official Annuaire des Entreprises API with disk caching and polite throttling."""
    dep = settings.scope.department
    cache_path = paths.silver_dir / f"annuaire_cache_{dep}.json"

    cache: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))

    missing = [s for s in sirens if s not in cache]
    if not missing:
        return cache

    api_url = str(settings.sources.annuaire_entreprises_api)
    print(f"  Querying Annuaire des Entreprises API for {len(missing)} SIRENs "
          f"(cached: {len(cache)}, delay: {REQUEST_DELAY_SECONDS}s)...")

    with httpx.Client(
        headers={"User-Agent": USER_AGENT},
        timeout=httpx.Timeout(20.0),
    ) as client:
        for idx, siren in enumerate(missing, start=1):
            for attempt in range(3):
                try:
                    resp = client.get(api_url, params={"q": siren, "per_page": 1})
                    if resp.status_code == 429:
                        wait = 2.0 * (attempt + 1)
                        time.sleep(wait)
                        continue
                    resp.raise_for_status()
                    cache[siren] = _parse_api_record(siren, resp.json())
                    break
                except httpx.HTTPError:
                    if attempt == 2:
                        cache[siren] = {
                            "siren": siren,
                            "api_found": False,
                            "api_error": True,
                            "api_source_url": f"https://annuaire-entreprises.data.gouv.fr/entreprise/{siren}",
                            "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
                        }
                    else:
                        time.sleep(1.5 * (attempt + 1))

            # Persist cache periodically every 50 calls so interrupted runs never lose work
            if idx % 50 == 0 or idx == len(missing):
                cache_path.write_text(
                    json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                print(f"    -> enriched {idx}/{len(missing)} SIRENs")

            time.sleep(REQUEST_DELAY_SECONDS)

    return cache


def merge_api_enrichment(
    entities_df: pd.DataFrame, cache: dict[str, dict[str, Any]]
) -> pd.DataFrame:
    """Left-join cached official API attributes onto the unique entities Silver table."""
    if not cache:
        df = entities_df.copy()
        df["api_enriched"] = False
        return df

    api_df = pd.DataFrame(list(cache.values()))
    api_df["api_enriched"] = True
    keep_cols = [
        c
        for c in [
            "siren",
            "api_enriched",
            "api_found",
            "api_nom_complet",
            "api_nature_juridique",
            "api_activite_principale",
            "api_etat_administratif",
            "api_categorie_entreprise",
            "api_tranche_effectif_code",
            "api_tranche_effectif_label",
            "api_est_ess",
            "api_est_association",
            "api_identifiant_association",
            "api_est_service_public",
            "api_est_siae",
        ]
        if c in api_df.columns
    ]

    merged = entities_df.merge(api_df[keep_cols], on="siren", how="left")
    merged["api_enriched"] = merged["api_enriched"].eq(True)
    for bcol in ("api_found", "api_est_ess", "api_est_association", "api_est_service_public", "api_est_siae"):
        if bcol in merged.columns:
            merged[bcol] = merged[bcol].eq(True)
    return merged
