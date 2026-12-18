"""Layer 1 + Layer 2 deterministic qualification rules based on INSEE CJ/NAF and official API flags."""

import re
from typing import Any

import pandas as pd

# Canonical target families (French labels matching the brief and final 2-page note)
FAMILY_ASSOC_MEDICOSOCIAL = "Association / Fondation - Medico-social & Sante"
FAMILY_ASSOC_ESS_AUTRE = "Association / Fondation / ESS - Autre"
FAMILY_BAILLEUR_SOCIAL = "Bailleur social (HLM / OPH / ESH)"
FAMILY_SANTE_PUBLIC_PRIVE = "Sante / Medico-social (Public ou Prive)"
FAMILY_PUBLIC = "Collectivite / Secteur public"
FAMILY_PROMOTEUR = "Promoteur / Constructeur immobilier"
FAMILY_ENTREPRISE = "Entreprise (Commerce, Industrie, Services, Agriculture)"
FAMILY_NON_DETERMINE = "Non determine"

# Official INSEE Catégorie Juridique (CJ) groups
CJ_HLM_EXACT = {"4110", "5546", "5547", "5548", "5646", "5647", "5648", "5551", "5651", "7381"}
CJ_HOSPITAL_PUBLIC = {"7364", "7365", "7366"}
CJ_PROMOTEUR_SCCV = {"6541"}
CJ_SCI_AMBIGUOUS = {"6540", "6599", "6542", "6543", "6544"}
CJ_AGRI = {"6597", "6598", "6533", "6534", "6535", "6536"}

# Ambiguous real-estate / holding APE codes that hide the true end-user
APE_AMBIGUOUS_IMMO = {"68.20B", "68.20A", "68.31Z", "68.32A", "64.20Z", "70.10Z"}

# Unambiguous official name markers (legal designations, not guesses)
BAILLEUR_NAME_RE = re.compile(
    r"\b(HLM|H\s+L\s+M|HABITATIONS?\s+A\s+LOYER\s+MODERE|HABITAT\s+LOYER\s+MODERE|"
    r"OFFICE\s+PUBLIC\s+DE\s+L['\s]HABITAT|OPH\b|ENTREPRISE\s+SOCIALE\s+POUR\s+L['\s]HABITAT|"
    r"ESH\b|IMMOBILIERE\s+3F|CDC\s+HABITAT\s+SOCIAL|BATIGERE|VALOPHIS|ADOMA|"
    r"SEQENS|LOGIREP|1001\s+VIES\s+HABITAT|EFIDIS|OSICA|ERIGERE|ICF\s+HABITAT|"
    r"ANTIN\s+RESIDENCES|FRANCE\s+HABITATION|LES\s+RESIDENCES\s+YVELINES|DOMNIS)\b",
    re.IGNORECASE,
)

MEDICOSOCIAL_NAME_RE = re.compile(
    r"\b(APEI|APAJH|ADAPEI|UNAPEI|HANDICAP|AUTISM|EHPAD|DEPENDANCE|PERSONNES\s+AGEES|"
    r"MEDICO|SANTE|HOPITAL|HOSPITALIER|CLINIQUE|CLINIC|CROIX\s+ROUGE|EMMAUS|"
    r"FOYER\s+D['\s]ACCUEIL|INSTITUT\s+MEDICO|SOLIDARITE\s+LOGEMENT|SNL)\b",
    re.IGNORECASE,
)

LLM_HINT_NAME_RE = re.compile(
    r"\b(CLINIC|CLINIQUE|SANTE|MEDICAL|MEDICO|EHPAD|SENIOR|KORIAN|ORPEA|DOMUSVI|EMEIS|"
    r"FRANCISCAIN|DIOCES|PAROISS|CONGREGATION|ASCLEPIA|FOYER|SOLIDAR|HABITAT|SOCIAL|"
    r"CRECHE|ECOLE|INSTITUT|SOIN|REINE|RESIDENCE)\b",
    re.IGNORECASE,
)


def _norm_str(val: Any) -> str:
    if val is None or pd.isna(val):
        return ""
    return str(val).strip()


def _norm_ape(val: Any) -> str:
    """Normalize APE/NAF to dotted format like '68.20B'."""
    s = _norm_str(val).upper()
    if len(s) == 5 and "." not in s:
        return f"{s[:2]}.{s[2:]}"
    return s


def classify_entity_row(row: dict[str, Any]) -> dict[str, Any]:
    """Classify a single legal entity using transparent, ordered deterministic rules.

    Returns family, confidence, rule_id, classification_layer, justification,
    source_url, and whether this entity should be reviewed by Layer 3 (LLM agent).
    """
    cj_sit = _norm_str(row.get("cj_sitadel"))
    ape_sit = _norm_ape(row.get("ape_sitadel"))
    cj_api = _norm_str(row.get("api_nature_juridique"))
    ape_api = _norm_ape(row.get("api_activite_principale"))

    # Prefer official API code when available, fallback to Sitadel
    cj = cj_api or cj_sit
    ape = ape_api or ape_sit
    denom = _norm_str(row.get("api_nom_complet")) or _norm_str(row.get("denom_sitadel"))
    siren = _norm_str(row.get("siren"))

    est_ess = bool(row.get("api_est_ess", False))
    est_assoc = bool(row.get("api_est_association", False))
    rna = _norm_str(row.get("api_identifiant_association"))
    est_sp = bool(row.get("api_est_service_public", False))
    api_found = bool(row.get("api_found", False))

    nb_ms = int(row.get("nb_medicosocial_projects") or 0)
    lgt_social = int(row.get("total_lgt_social") or 0)
    surf_loc = float(row.get("total_surf_loc_creee") or 0.0)
    last_year = int(row.get("last_auth_year") or 0)

    source_url = (
        f"https://annuaire-entreprises.data.gouv.fr/entreprise/{siren}"
        if siren
        else _norm_str(row.get("sitadel_source_url"))
    )
    layer_api = "layer2_api_rule" if api_found else "layer1_sitadel_rule"

    def _result(
        family: str,
        confidence: str,
        rule_id: str,
        justification: str,
        layer: str = "layer1_sitadel_rule",
        needs_llm: bool = False,
    ) -> dict[str, Any]:
        return {
            "family": family,
            "confidence": confidence,
            "rule_id": rule_id,
            "classification_layer": layer,
            "justification": justification,
            "source_url": source_url,
            "needs_llm_review": needs_llm,
        }

    # --- RULE 1: Bailleur social (HLM / OPH / ESH) ---
    if cj in CJ_HLM_EXACT:
        return _result(
            FAMILY_BAILLEUR_SOCIAL,
            "haute",
            "R01_CJ_HLM",
            f"Categorie juridique officielle HLM/OPH (CJ={cj}).",
            layer=layer_api,
        )
    if BAILLEUR_NAME_RE.search(denom) and not ape.startswith("41.10"):
        return _result(
            FAMILY_BAILLEUR_SOCIAL,
            "haute",
            "R02_NAME_BAILLEUR",
            f"Denomination officielle de bailleur social / HLM (APE={ape or 'NA'}, lgt_social={lgt_social}).",
            layer=layer_api,
        )

    # --- RULE 2 & 3: Associations, Fondations & ESS (Buddimm core targets) ---
    is_assoc_or_fond = cj.startswith(("92", "93")) or est_assoc or bool(rna)
    if is_assoc_or_fond or est_ess:
        is_ms_signal = (
            ape.startswith(("86.", "87.", "88."))
            or nb_ms > 0
            or bool(MEDICOSOCIAL_NAME_RE.search(denom))
        )
        proof_parts = []
        if cj.startswith(("92", "93")):
            proof_parts.append(f"CJ={cj}")
        if rna:
            proof_parts.append(f"RNA={rna}")
        if est_ess:
            proof_parts.append("ESS officiel (API)")
        if ape:
            proof_parts.append(f"APE={ape}")
        if nb_ms > 0:
            proof_parts.append(f"{nb_ms} permis medico-social/sante")

        layer_used = "layer2_api_rule" if (est_ess or rna or est_assoc) else "layer1_sitadel_rule"
        if is_ms_signal:
            return _result(
                FAMILY_ASSOC_MEDICOSOCIAL,
                "haute",
                "R03_ASSOC_ESS_MEDICOSOCIAL",
                "Association/Fondation/ESS avec signal medico-social ou sante ("
                + ", ".join(proof_parts)
                + ").",
                layer=layer_used,
            )
        return _result(
            FAMILY_ASSOC_ESS_AUTRE,
            "haute",
            "R04_ASSOC_ESS_AUTRE",
            "Association/Fondation/ESS hors medico-social direct ("
            + ", ".join(proof_parts)
            + ").",
            layer=layer_used,
        )

    # --- RULE 4: Etablissement de sante / medico-social (Public ou Prive non-ESS) ---
    if cj in CJ_HOSPITAL_PUBLIC or ape.startswith(("86.", "87.", "88.")):
        return _result(
            FAMILY_SANTE_PUBLIC_PRIVE,
            "haute",
            "R05_SANTE_MEDICOSOCIAL",
            f"Activite officielle sante/medico-social/action sociale (CJ={cj}, APE={ape}).",
            layer=layer_api,
        )

    # --- RULE 5: Collectivite / Secteur public ---
    if cj.startswith(("71", "72", "73", "74")) or ape.startswith("84.") or est_sp:
        return _result(
            FAMILY_PUBLIC,
            "haute",
            "R06_SECTEUR_PUBLIC",
            f"Personne morale de droit public / collectivite (CJ={cj}, APE={ape}).",
            layer="layer2_api_rule" if est_sp else "layer1_sitadel_rule",
        )

    # --- RULE 6: Promoteur / Constructeur immobilier ---
    if cj in CJ_PROMOTEUR_SCCV or ape.startswith(("41.10", "41.20")) or ape == "68.10Z":
        return _result(
            FAMILY_PROMOTEUR,
            "haute",
            "R07_PROMOTEUR_IMMO",
            f"Promoteur, SCCV ou marchand de biens (CJ={cj}, APE={ape}).",
            layer="layer1_sitadel_rule",
        )

    # --- RULE 7: Ambiguous SCI / Fonciere / Holding -> Non determine (+ flag high-value for Layer 3 LLM) ---
    if cj in CJ_SCI_AMBIGUOUS or ape in APE_AMBIGUOUS_IMMO:
        high_value_ambiguous = (
            nb_ms > 0
            or bool(LLM_HINT_NAME_RE.search(denom))
            or (last_year >= 2024 and surf_loc >= 1500)
        )
        return _result(
            FAMILY_NON_DETERMINE,
            "faible",
            "R08_SCI_FONCIERE_AMBIGUE",
            f"SCI ou fonciere a code generique (CJ={cj}, APE={ape}) : usage reel non determine sans preuve complementaire.",
            layer="layer1_sitadel_rule",
            needs_llm=high_value_ambiguous,
        )

    # --- RULE 8: Entreprise commerciale, industrielle, services ou agricole ---
    if cj in CJ_AGRI or ape.startswith(("01.", "02.", "03.")):
        return _result(
            FAMILY_ENTREPRISE,
            "haute",
            "R09_ENTREPRISE_AGRI",
            f"Exploitation ou societe agricole (CJ={cj}, APE={ape}).",
            layer="layer1_sitadel_rule",
        )
    if ape and cj.startswith(("5", "6")):
        # Check if name still hints at health/social despite commercial code
        needs_llm_check = nb_ms > 0 and bool(LLM_HINT_NAME_RE.search(denom))
        return _result(
            FAMILY_ENTREPRISE,
            "moyenne" if needs_llm_check else "haute",
            "R10_ENTREPRISE_OPERANTE",
            f"Societe commerciale/services identifiee par son code APE (CJ={cj}, APE={ape}).",
            layer="layer1_sitadel_rule",
            needs_llm=needs_llm_check,
        )

    # --- FALLBACK: Missing or unrecognized codes -> Non determine ---
    return _result(
        FAMILY_NON_DETERMINE,
        "faible",
        "R99_FALLBACK_INCONNU",
        f"Codes insuffisants ou non couverts par les regles (CJ={cj or 'NA'}, APE={ape or 'NA'}).",
        layer="layer1_sitadel_rule",
        needs_llm=nb_ms > 0,
    )


def apply_deterministic_rules(entities_df: pd.DataFrame) -> pd.DataFrame:
    """Apply classify_entity_row across all unique entities and append qualification columns."""
    records = entities_df.to_dict(orient="records")
    classified = [classify_entity_row(r) for r in records]
    qual_df = pd.DataFrame(classified)
    return pd.concat([entities_df.reset_index(drop=True), qual_df], axis=1)
