"""Unit tests covering deterministic INSEE rules, privacy stripping, LLM guardrails, and Gold consolidation."""

import pandas as pd
import pytest

from src.agent import AgentDecision, build_entity_prompt_payload, consolidate_unique_permits
from src.enrichment import _parse_api_record
from src.rules import (
    FAMILY_ASSOC_ESS_AUTRE,
    FAMILY_ASSOC_MEDICOSOCIAL,
    FAMILY_BAILLEUR_SOCIAL,
    FAMILY_ENTREPRISE,
    FAMILY_NON_DETERMINE,
    FAMILY_PROMOTEUR,
    FAMILY_PUBLIC,
    FAMILY_SANTE_PUBLIC_PRIVE,
    classify_entity_row,
)


def test_rule_hlm_by_cj_code() -> None:
    res = classify_entity_row(
        {
            "siren": "123456789",
            "denom_sitadel": "OFFICE PUBLIC HABITAT TEST",
            "cj_sitadel": "4110",
            "ape_sitadel": "68.20A",
        }
    )
    assert res["family"] == FAMILY_BAILLEUR_SOCIAL
    assert res["rule_id"] == "R01_CJ_HLM"
    assert res["confidence"] == "haute"
    assert res["needs_llm_review"] is False


def test_rule_association_medicosocial_via_ape_or_building_flag() -> None:
    res = classify_entity_row(
        {
            "siren": "775661390",
            "denom_sitadel": "ASSOCIATION EXEMPLE HANDICAP",
            "cj_sitadel": "9220",
            "ape_sitadel": "87.20A",
            "api_est_ess": True,
            "api_identifiant_association": "W784000001",
            "nb_medicosocial_projects": 1,
        }
    )
    assert res["family"] == FAMILY_ASSOC_MEDICOSOCIAL
    assert res["classification_layer"] == "layer2_api_rule"
    assert "RNA=W784000001" in res["justification"]
    assert res["source_url"] == "https://annuaire-entreprises.data.gouv.fr/entreprise/775661390"


def test_rule_ess_detected_by_api_even_with_commercial_cj() -> None:
    res = classify_entity_row(
        {
            "siren": "400000001",
            "denom_sitadel": "COOPERATIVE SOLIDAIRE YVELINES",
            "cj_sitadel": "5710",
            "ape_sitadel": "68.20B",
            "api_est_ess": True,
            "api_found": True,
        }
    )
    assert res["family"] == FAMILY_ASSOC_ESS_AUTRE
    assert res["classification_layer"] == "layer2_api_rule"


def test_rule_public_commune() -> None:
    res = classify_entity_row(
        {
            "siren": "217806462",
            "denom_sitadel": "COMMUNE DE VERSAILLES",
            "cj_sitadel": "7210",
            "ape_sitadel": "84.11Z",
        }
    )
    assert res["family"] == FAMILY_PUBLIC
    assert res["rule_id"] == "R06_SECTEUR_PUBLIC"


def test_rule_promoteur_sccv() -> None:
    res = classify_entity_row(
        {
            "siren": "800000002",
            "denom_sitadel": "SCCV LES JARDINS DU PARC",
            "cj_sitadel": "6541",
            "ape_sitadel": "41.10A",
        }
    )
    assert res["family"] == FAMILY_PROMOTEUR
    assert res["rule_id"] == "R07_PROMOTEUR_IMMO"


def test_rule_private_health_clinic() -> None:
    res = classify_entity_row(
        {
            "siren": "500000003",
            "denom_sitadel": "CLINIQUE PRIVEE YVELINES",
            "cj_sitadel": "5710",
            "ape_sitadel": "86.10Z",
        }
    )
    assert res["family"] == FAMILY_SANTE_PUBLIC_PRIVE


def test_rule_opaque_sci_stays_non_determine_and_flags_high_value_for_llm() -> None:
    # Low-value generic SCI -> Non determine, no LLM needed
    low_val = classify_entity_row(
        {
            "siren": "900000001",
            "denom_sitadel": "SCI DU CHENE",
            "cj_sitadel": "6540",
            "ape_sitadel": "68.20B",
            "nb_medicosocial_projects": 0,
            "last_auth_year": 2019,
            "total_surf_loc_creee": 200.0,
        }
    )
    assert low_val["family"] == FAMILY_NON_DETERMINE
    assert low_val["needs_llm_review"] is False

    # High-value ambiguous SCI with medico-social permit -> Non determine + flagged for Layer 3 LLM
    high_val = classify_entity_row(
        {
            "siren": "900000002",
            "denom_sitadel": "KORIAN IMMOBILIER",
            "cj_sitadel": "6540",
            "ape_sitadel": "68.20B",
            "nb_medicosocial_projects": 1,
            "last_auth_year": 2024,
            "total_surf_loc_creee": 2500.0,
        }
    )
    assert high_val["family"] == FAMILY_NON_DETERMINE
    assert high_val["needs_llm_review"] is True


def test_privacy_api_parser_strips_dirigeants() -> None:
    fake_api_payload = {
        "results": [
            {
                "siren": "111222333",
                "nom_complet": "ASSOCIATION TEST",
                "nature_juridique": "9220",
                "activite_principale": "88.10A",
                "tranche_effectif_salarie": "12",
                "dirigeants": [
                    {"nom": "DUPONT", "prenoms": "JEAN", "qualite": "President"}
                ],
                "complements": {
                    "est_ess": True,
                    "est_association": True,
                    "identifiant_association": "W780000123",
                },
            }
        ]
    }
    parsed = _parse_api_record("111222333", fake_api_payload)
    assert "dirigeants" not in parsed
    assert "DUPONT" not in str(parsed)
    assert parsed["api_est_ess"] is True
    assert parsed["api_tranche_effectif_label"] == "20-49 salaries"


def test_llm_agent_honesty_guardrail_forces_non_determine() -> None:
    # Even if an LLM guesses a family with low confidence, Pydantic forces Non determine
    decision = AgentDecision(
        family=FAMILY_ENTREPRISE,
        confidence="faible",
        reasoning="SCI generique sans activite identifiable.",
        evidence_basis="insuffisant",
    )
    assert decision.family == FAMILY_NON_DETERMINE
    assert decision.confidence == "faible"

    # Privacy check on LLM prompt payload
    payload = build_entity_prompt_payload(
        {
            "siren": "111222333",
            "denom_sitadel": "SCI EXEMPLE",
            "dirigeants": "SHOULD NEVER APPEAR",
            "nb_permits_unique": 3,
        }
    )
    assert "dirigeants" not in payload
    assert "SHOULD NEVER APPEAR" not in str(payload)


def test_consolidate_unique_permits_merges_mixed_flags() -> None:
    df = pd.DataFrame(
        [
            {
                "NUM_DAU": "PC078001230001",
                "source_table": "logements",
                "SIREN_DEM": "111222333",
                "DENOM_DEM": "ASSOC MIXTE",
                "SURF_HAB_CREEE": 1200.0,
                "SURF_LOC_CREEE": pd.NA,
                "SURF_PUB_CREEE": pd.NA,
                "TYPE_SERVICE_PUBLIC": pd.NA,
                "service_public_label": pd.NA,
                "is_medicosocial_project": False,
                "is_mixed_permit": True,
            },
            {
                "NUM_DAU": "PC078001230001",
                "source_table": "locaux",
                "SIREN_DEM": "111222333",
                "DENOM_DEM": "ASSOC MIXTE",
                "SURF_HAB_CREEE": pd.NA,
                "SURF_LOC_CREEE": 450.0,
                "SURF_PUB_CREEE": 450.0,
                "TYPE_SERVICE_PUBLIC": "4",
                "service_public_label": "Action sociale",
                "is_medicosocial_project": True,
                "is_mixed_permit": True,
            },
        ]
    )
    consolidated = consolidate_unique_permits(df)
    assert len(consolidated) == 1
    row = consolidated.iloc[0]
    assert row["permit_scope"] == "mixte"
    assert row["SURF_HAB_CREEE"] == pytest.approx(1200.0)
    assert row["SURF_LOC_CREEE"] == pytest.approx(450.0)
    assert bool(row["is_medicosocial_project"]) is True
