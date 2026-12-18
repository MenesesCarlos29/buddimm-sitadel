"""Layer 3 LLM Agent for ambiguous high-value legal entities + Gold table assembly.

Design principles:
- Only invoked on high-value ambiguous entities (e.g. generic SCI / holding codes with major
  permits or medico-social signals), never blindly across all 3,849 entities.
- Strict Pydantic output validation with an explicit honesty guardrail (`Non determine` when
  evidence is insufficient or confidence is low).
- Privacy-safe payload: sends only legal-entity attributes, never natural-person names.
- Supports free cloud APIs (Gemini, Groq) and local Ollama via plain `httpx` + disk caching.
- Clean pass-through mode when no API key is configured, so Gold tables and downstream analytics
  still build reproducibly.
"""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Literal

import httpx
import pandas as pd
from pydantic import BaseModel, Field, ValidationError, model_validator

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

FamilyLabel = Literal[
    "Association / Fondation - Medico-social & Sante",
    "Association / Fondation / ESS - Autre",
    "Bailleur social (HLM / OPH / ESH)",
    "Sante / Medico-social (Public ou Prive)",
    "Collectivite / Secteur public",
    "Promoteur / Constructeur immobilier",
    "Entreprise (Commerce, Industrie, Services, Agriculture)",
    "Non determine",
]

ConfidenceLevel = Literal["haute", "moyenne", "faible"]
EvidenceBasis = Literal["denomination_publique", "activite_et_permis", "insuffisant"]

SYSTEM_PROMPT = f"""Tu es un analyste data specialise en immobilier francais, donnees Sitadel et secteur medico-social/ESS.
Ta mission : qualifier UNE personne morale ambigue (souvent une SCI, une fonciere ou une holding a code APE 68.20B / 70.10Z) dans UNE SEULE famille parmi la liste fermee ci-dessous.

FAMILLES AUTORISEES (utilise la chaine EXACTE) :
1. "{FAMILY_ASSOC_MEDICOSOCIAL}" (association, fondation, congregation ou ESS a vocation sante/handicap/personnes agees/social)
2. "{FAMILY_ASSOC_ESS_AUTRE}" (autre association, fondation, diocese, enseignement prive associatif, ESS)
3. "{FAMILY_BAILLEUR_SOCIAL}" (organisme HLM, OPH, ESH, SEM/fonciere de logement social)
4. "{FAMILY_SANTE_PUBLIC_PRIVE}" (groupe ou fonciere privee/publique de sante, EHPAD, cliniques, ex: Korian, Clariane, DomusVi, BHM Clinic)
5. "{FAMILY_PUBLIC}" (collectivite, SEM/SPL d'amenagement public, etablissement public)
6. "{FAMILY_PROMOTEUR}" (promoteur immobilier, fonciere de promotion/investissement logistique ou tertiaire sans exploitant unique identifie)
7. "{FAMILY_ENTREPRISE}" (societe fonciere ou filiale clairement rattachee a une enseigne ou un groupe industriel/commercial connu, ex: McDonald's France, Immaldi/Aldi, Thales, Thoiry)
8. "{FAMILY_NON_DETERMINE}" (OBLIGATOIRE si la denomination est une SCI patrimoniale opaque ou generique sans preuve fiable, ex: SCI EFENDI, MILO, SCI DU PARC)

REGLES STRICTES D'HONNETETE ET DE FIABILITE :
- Utilise UNIQUEMENT les libelles INSEE fournis dans le JSON (ex. 68.20B = Location de terrains et d'autres biens immobiliers, JAMAIS de la sante). N'invente JAMAIS la signification d'un code APE ou CJ.
- Ne devine JAMAIS. Si la denomination est une SCI/SNC/SAS immobiliere generique ou un sigle obscur sans preuve publique claire de l'exploitant final (ex. SCI EFENDI, MILO, SNC ALTA CRP AUBERGENVILLE si tu n'es pas certain du groupe), reponds STRICTEMENT "{FAMILY_NON_DETERMINE}" avec confidence="faible" et evidence_basis="insuffisant".
- Ne classe JAMAIS en "{FAMILY_SANTE_PUBLIC_PRIVE}" ou "{FAMILY_ASSOC_MEDICOSOCIAL}" si `nb_permis_signal_medicosocial == 0` ET que le nom ne contient aucun marqueur clair de sante/EHPAD/clinique/handicap/social.
- Un permis marque medico-social sur une SCI privee (ex: "SCI ASCLEPIA") ne suffit pas a en faire une association : si tu ne sais pas si c'est prive commercial ou associatif, classe en "{FAMILY_SANTE_PUBLIC_PRIVE}" uniquement si le nom/activite confirme le secteur sante, sinon "{FAMILY_NON_DETERMINE}".
- Reponds UNIQUEMENT en JSON valide respectant exactement ce schema :
{{
  "family": "<une des 8 chaines exactes>",
  "confidence": "haute" | "moyenne" | "faible",
  "reasoning": "<justification concise en francais, max 220 caracteres, factuelle>",
  "evidence_basis": "denomination_publique" | "activite_et_permis" | "insuffisant"
}}
"""


class AgentDecision(BaseModel):
    """Strict structured output returned by Layer 3 LLM Agent."""

    family: FamilyLabel
    confidence: ConfidenceLevel
    reasoning: str = Field(..., min_length=5, max_length=300)
    evidence_basis: EvidenceBasis

    @model_validator(mode="after")
    def enforce_honesty_guardrail(self) -> "AgentDecision":
        """Force `Non determine` whenever confidence is low or evidence is insufficient."""
        if self.confidence == "faible" or self.evidence_basis == "insuffisant":
            self.family = FAMILY_NON_DETERMINE
            self.confidence = "faible"
            self.evidence_basis = "insuffisant"
        return self


@dataclass(frozen=True)
class LLMProviderConfig:
    """Resolved provider endpoint, model, key, and polite delay."""

    provider: Literal["gemini", "groq", "ollama"]
    model: str
    api_key: str | None
    base_url: str
    delay_seconds: float


def load_dotenv_file(env_path: Path) -> None:
    """Load KEY=VALUE pairs from a local .env file without overriding OS environment vars."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and value and key not in os.environ:
            os.environ[key] = value


def resolve_llm_config(
    project_root: Path,
    preferred_provider: str | None = None,
) -> LLMProviderConfig | None:
    """Resolve the active LLM provider from `.env` or environment variables."""
    load_dotenv_file(project_root / ".env")
    provider_choice = (preferred_provider or os.environ.get("LLM_PROVIDER", "")).strip().lower()

    gemini_key = os.environ.get("GEMINI_API_KEY", "").strip()
    groq_key = os.environ.get("GROQ_API_KEY", "").strip()
    ollama_model = os.environ.get("OLLAMA_MODEL", "").strip()
    ollama_url = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").strip().rstrip("/")

    custom_delay = os.environ.get("LLM_DELAY_SECONDS", "").strip()

    def _delay(default: float) -> float:
        try:
            return float(custom_delay) if custom_delay else default
        except ValueError:
            return default

    if provider_choice == "gemini" or (not provider_choice and gemini_key):
        if not gemini_key:
            return None
        model = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash").strip()
        return LLMProviderConfig(
            provider="gemini",
            model=model,
            api_key=gemini_key,
            base_url=f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            delay_seconds=_delay(4.2),  # Stay safely within free-tier RPM limits
        )

    if provider_choice == "groq" or (not provider_choice and groq_key):
        if not groq_key:
            return None
        model = os.environ.get("GROQ_MODEL", "openai/gpt-oss-120b").strip()
        return LLMProviderConfig(
            provider="groq",
            model=model,
            api_key=groq_key,
            base_url="https://api.groq.com/openai/v1/chat/completions",
            delay_seconds=_delay(2.2),  # Polite pacing for Groq free tier
        )

    if provider_choice == "ollama" or (not provider_choice and ollama_model):
        model = ollama_model or "llama3.1:8b"
        return LLMProviderConfig(
            provider="ollama",
            model=model,
            api_key=None,
            base_url=f"{ollama_url}/api/chat",
            delay_seconds=_delay(0.1),
        )

    return None


APE_OFFICIAL_LABELS: dict[str, str] = {
    "68.20B": "Location de terrains et d'autres biens immobiliers (generique)",
    "68.20A": "Location de logements (generique)",
    "68.31Z": "Agences immobilieres",
    "68.32A": "Administration d'immeubles et autres biens immobiliers",
    "64.20Z": "Activites des societes holding",
    "70.10Z": "Activites des sieges sociaux",
    "68.10Z": "Activites des marchands de biens immobiliers",
}

CJ_OFFICIAL_LABELS: dict[str, str] = {
    "6540": "Societe civile immobiliere (SCI)",
    "6599": "Autre societe civile",
    "6542": "Societe civile immobiliere d'attribution",
    "6543": "Societe civile cooperative de construction",
    "6544": "Societe civile immobiliere d'accession progressive",
    "5710": "SAS (Societe par actions simplifiee)",
    "5499": "SARL (Societe a responsabilite limitee)",
    "5202": "SNC (Societe en nom collectif)",
    "5515": "SA a conseil d'administration (souvent SEM)",
    "5599": "SA a conseil d'administration (autre)",
}


def build_entity_prompt_payload(row: dict[str, Any]) -> dict[str, Any]:
    """Extract ONLY legal-entity public attributes for LLM input (zero personal data)."""
    def _clean(val: Any) -> Any:
        if val is None or (isinstance(val, float) and pd.isna(val)) or pd.isna(val):
            return None
        return val

    denom = _clean(row.get("api_nom_complet")) or _clean(row.get("denom_sitadel"))
    cj = str(_clean(row.get("api_nature_juridique")) or _clean(row.get("cj_sitadel")) or "")
    ape = str(_clean(row.get("api_activite_principale")) or _clean(row.get("ape_sitadel")) or "")

    return {
        "siren": str(_clean(row.get("siren")) or ""),
        "denomination": str(denom or ""),
        "categorie_juridique_insee": cj,
        "categorie_juridique_libelle": CJ_OFFICIAL_LABELS.get(cj, "Autre personne morale"),
        "code_ape_naf": ape,
        "code_ape_libelle": APE_OFFICIAL_LABELS.get(ape, "Activite principale declaree"),
        "commune_siege": str(_clean(row.get("localite_dem")) or ""),
        "nb_permis_pc_yvelines": int(row.get("nb_permits_unique") or 0),
        "nb_permis_logements": int(row.get("nb_permits_logements") or 0),
        "nb_permis_locaux": int(row.get("nb_permits_locaux") or 0),
        "nb_permis_signal_medicosocial": int(row.get("nb_medicosocial_projects") or 0),
        "surface_hab_creee_m2": round(float(row.get("total_surf_hab_creee") or 0.0), 1),
        "surface_locaux_creee_m2": round(float(row.get("total_surf_loc_creee") or 0.0), 1),
        "logements_sociaux_declares": int(row.get("total_lgt_social") or 0),
        "api_est_ess": bool(row.get("api_est_ess", False)),
        "api_categorie_entreprise": str(_clean(row.get("api_categorie_entreprise")) or "Inconnue"),
        "api_tranche_effectif": str(_clean(row.get("api_tranche_effectif_label")) or "Inconnu"),
    }


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    """Strip markdown fences if present and parse a JSON object."""
    text = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if fence_match:
        text = fence_match.group(1)
    else:
        brace_start = text.find("{")
        brace_end = text.rfind("}")
        if brace_start != -1 and brace_end > brace_start:
            text = text[brace_start : brace_end + 1]
    parsed = json.loads(text)
    if not isinstance(parsed, dict):
        raise ValueError("Expected a JSON object from LLM response.")
    return parsed


def _call_provider_once(
    client: httpx.Client,
    config: LLMProviderConfig,
    user_message: str,
) -> str:
    """Execute one HTTP call to Gemini, Groq, or Ollama and return raw assistant text."""
    if config.provider == "gemini":
        payload = {
            "system_instruction": {"parts": [{"text": SYSTEM_PROMPT}]},
            "contents": [{"role": "user", "parts": [{"text": user_message}]}],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
            },
        }
        resp = client.post(
            config.base_url,
            params={"key": config.api_key},
            json=payload,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["candidates"][0]["content"]["parts"][0]["text"]

    if config.provider == "groq":
        payload = {
            "model": config.model,
            "temperature": 0.0,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
        }
        resp = client.post(
            config.base_url,
            headers={"Authorization": f"Bearer {config.api_key}"},
            json=payload,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"]

    # Local Ollama (/api/chat)
    payload = {
        "model": config.model,
        "stream": False,
        "format": "json",
        "options": {"temperature": 0.0},
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
    }
    resp = client.post(config.base_url, json=payload)
    resp.raise_for_status()
    data = resp.json()
    return data["message"]["content"]


def classify_entity_with_llm(
    row: dict[str, Any],
    client: httpx.Client,
    config: LLMProviderConfig,
    max_retries: int = 2,
) -> dict[str, Any]:
    """Classify one ambiguous legal entity with Pydantic validation and repair retries."""
    entity_payload = build_entity_prompt_payload(row)
    base_user_msg = (
        "Analyse cette personne morale publique issue de Sitadel (Yvelines 78) et renvoie le JSON demande :\n"
        + json.dumps(entity_payload, ensure_ascii=False, indent=2)
    )

    last_error = ""
    user_msg = base_user_msg
    for attempt in range(max_retries + 1):
        try:
            raw_text = _call_provider_once(client, config, user_msg)
            parsed = _extract_json_object(raw_text)
            decision = AgentDecision.model_validate(parsed)
            return {
                "siren": entity_payload["siren"],
                "status": "ok",
                "family": decision.family,
                "confidence": decision.confidence,
                "reasoning": decision.reasoning,
                "evidence_basis": decision.evidence_basis,
                "provider": config.provider,
                "model": config.model,
                "attempts": attempt + 1,
                "classified_at_utc": datetime.now(timezone.utc).isoformat(),
            }
        except httpx.HTTPStatusError as exc:
            status_code = exc.response.status_code
            last_error = f"HTTP {status_code}: {exc.response.text[:200]}"
            if status_code == 429 and attempt < max_retries:
                time.sleep(10.0 * (attempt + 1))
                continue
            if status_code in (500, 502, 503, 504) and attempt < max_retries:
                time.sleep(4.0 * (attempt + 1))
                continue
            break
        except (httpx.HTTPError, KeyError, IndexError) as exc:
            last_error = f"Transport/parse error: {exc}"
            if attempt < max_retries:
                time.sleep(2.0 * (attempt + 1))
                continue
            break
        except (json.JSONDecodeError, ValidationError, ValueError) as exc:
            last_error = f"Schema validation error: {exc}"
            # Repair loop: feed exact validation error back so the LLM fixes its JSON
            user_msg = (
                f"{base_user_msg}\n\n"
                f"ATTENTION : ta reponse precedente etait invalide ({last_error[:300]}). "
                "Corrige et renvoie uniquement un objet JSON strictement conforme au schema."
            )

    return {
        "siren": entity_payload["siren"],
        "status": "error_fallback",
        "family": FAMILY_NON_DETERMINE,
        "confidence": "faible",
        "reasoning": f"Repli automatique apres echec de validation LLM ({last_error[:120]}).",
        "evidence_basis": "insuffisant",
        "provider": config.provider,
        "model": config.model,
        "attempts": max_retries + 1,
        "error": last_error[:300],
        "classified_at_utc": datetime.now(timezone.utc).isoformat(),
    }


def run_llm_on_candidates(
    candidates_df: pd.DataFrame,
    config: LLMProviderConfig | None,
    cache_path: Path,
    limit: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Run Layer 3 LLM agent on flagged ambiguous entities with persistent JSON caching."""
    cache: dict[str, dict[str, Any]] = {}
    if cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))

    if config is None:
        return cache

    subset = candidates_df.head(limit) if limit else candidates_df
    rows = subset.to_dict(orient="records")
    # Re-try previously errored entries if a provider is now available; skip valid cached items
    pending = [
        r
        for r in rows
        if str(r.get("siren") or r.get("entity_key")) not in cache
        or cache[str(r.get("siren") or r.get("entity_key"))].get("status") != "ok"
    ]

    if not pending:
        print(f"  All {len(subset)} Layer 3 candidates already cached in {cache_path.name}.")
        return cache

    print(
        f"  Running Layer 3 LLM Agent ({config.provider} / {config.model}) "
        f"on {len(pending)} entities (cached: {len(cache)}, delay: {config.delay_seconds}s)..."
    )

    with httpx.Client(timeout=httpx.Timeout(45.0)) as client:
        for idx, row in enumerate(pending, start=1):
            key = str(row.get("siren") or row.get("entity_key"))
            result = classify_entity_with_llm(row, client, config)
            cache[key] = result

            if idx % 10 == 0 or idx == len(pending):
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                cache_path.write_text(
                    json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                print(
                    f"    -> processed {idx}/{len(pending)} "
                    f"(last: {row.get('denom_sitadel', '')[:30]} => {result['family']})"
                )

            if idx < len(pending):
                time.sleep(config.delay_seconds)

    return cache


def consolidate_unique_permits(silver_permits_df: pd.DataFrame) -> pd.DataFrame:
    """Consolidate Silver permits to exactly 1 row per unique NUM_DAU (merging mixed permits).

    A mixed permit appears in both Sitadel `logements` and `locaux` files under the same NUM_DAU.
    Consolidating prevents double-counting permits while preserving both housing and non-residential
    floor areas and any medico-social building flag from either file.
    """
    df = silver_permits_df.copy()
    df["entity_key"] = df["SIREN_DEM"].fillna("NOSIREN::" + df["DENOM_DEM"].fillna("UNKNOWN"))

    # Separate clean single-row permits vs mixed permits for speed
    counts = df["NUM_DAU"].value_counts()
    mixed_ids = set(counts[counts > 1].index)

    single_df = df[~df["NUM_DAU"].isin(mixed_ids)].copy()
    single_df["permit_scope"] = single_df["source_table"]

    if not mixed_ids:
        return single_df.reset_index(drop=True)

    mixed_raw = df[df["NUM_DAU"].isin(mixed_ids)].copy()
    merged_rows: list[dict[str, Any]] = []
    for num_dau, grp in mixed_raw.groupby("NUM_DAU", sort=False):
        # Start from the logements row (if present), then fill missing/locaux fields from locaux row
        log_rows = grp[grp["source_table"] == "logements"]
        loc_rows = grp[grp["source_table"] == "locaux"]
        base = log_rows.iloc[0].to_dict() if not log_rows.empty else grp.iloc[0].to_dict()

        if not loc_rows.empty:
            loc = loc_rows.iloc[0]
            for col in ("SURF_LOC_CREEE", "SURF_PUB_CREEE", "TYPE_SERVICE_PUBLIC", "service_public_label"):
                if pd.notna(loc.get(col)):
                    base[col] = loc.get(col)
            for col in ("DENOM_DEM", "SIREN_DEM", "APE_DEM", "CJ_DEM", "ADR_LOCALITE_TER", "ADR_CODPOST_TER"):
                if pd.isna(base.get(col)) and pd.notna(loc.get(col)):
                    base[col] = loc.get(col)

        base["source_table"] = "mixte"
        base["permit_scope"] = "mixte"
        base["is_mixed_permit"] = True
        base["is_medicosocial_project"] = bool(grp["is_medicosocial_project"].any())
        merged_rows.append(base)

    mixed_df = pd.DataFrame(merged_rows)
    if single_df.empty:
        return mixed_df.reset_index(drop=True)
    consolidated = pd.concat([single_df, mixed_df], ignore_index=True)
    return consolidated


def build_gold_tables(
    entities_rules_df: pd.DataFrame,
    silver_permits_df: pd.DataFrame,
    llm_cache: dict[str, dict[str, Any]],
    settings: Settings,
    paths: ProjectPaths,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Merge Layer 3 LLM decisions into Gold entities and join onto unique Gold permits."""
    entities = entities_rules_df.copy()
    entities["llm_reviewed"] = False
    entities["llm_status"] = "not_needed"
    entities["llm_provider"] = pd.NA
    entities["llm_model"] = pd.NA

    applied_reclassified = 0
    applied_confirmed_non_det = 0
    pending_count = 0
    error_count = 0

    for idx, row in entities.iterrows():
        if not bool(row.get("needs_llm_review", False)):
            continue
        key = str(row.get("siren") or row.get("entity_key"))
        cached = llm_cache.get(key)
        if not cached:
            entities.at[idx, "llm_status"] = "pending_api_key"
            pending_count += 1
            continue

        entities.at[idx, "llm_reviewed"] = True
        entities.at[idx, "llm_provider"] = cached.get("provider")
        entities.at[idx, "llm_model"] = cached.get("model")

        if cached.get("status") != "ok":
            entities.at[idx, "llm_status"] = "error_fallback"
            error_count += 1
            continue

        new_family = cached["family"]
        entities.at[idx, "family"] = new_family
        entities.at[idx, "confidence"] = cached["confidence"]
        entities.at[idx, "rule_id"] = "L3_LLM_AGENT"
        entities.at[idx, "classification_layer"] = "layer3_llm_agent"
        entities.at[idx, "justification"] = (
            f"[Agent IA - {cached.get('provider')}/{cached.get('model')}] {cached['reasoning']}"
        )
        if new_family == FAMILY_NON_DETERMINE:
            entities.at[idx, "llm_status"] = "confirmed_non_determine"
            applied_confirmed_non_det += 1
        else:
            entities.at[idx, "llm_status"] = "reclassified"
            applied_reclassified += 1

    # Consolidate permits to 1 row per NUM_DAU and join entity qualification
    permits_unique = consolidate_unique_permits(silver_permits_df)
    entity_join_cols = [
        "entity_key",
        "family",
        "confidence",
        "rule_id",
        "classification_layer",
        "justification",
        "source_url",
        "api_est_ess",
        "api_est_association",
        "api_identifiant_association",
        "api_tranche_effectif_label",
        "api_categorie_entreprise",
        "nb_permits_unique",
        "llm_status",
    ]
    permits_gold = permits_unique.merge(
        entities[entity_join_cols],
        on="entity_key",
        how="left",
    )

    # Save Gold canonical Parquet tables + human-readable CSV views
    dep = settings.scope.department
    paths.gold_dir.mkdir(parents=True, exist_ok=True)
    views_dir = paths.gold_dir / "views"
    views_dir.mkdir(parents=True, exist_ok=True)

    ent_parquet = paths.gold_dir / f"entities_{dep}_qualified.parquet"
    perm_parquet = paths.gold_dir / f"permits_{dep}_qualified.parquet"
    entities.to_parquet(ent_parquet, index=False)
    permits_gold.to_parquet(perm_parquet, index=False)

    entities.to_csv(views_dir / f"entities_{dep}_qualified.csv", index=False, encoding="utf-8")
    permits_gold.to_csv(views_dir / f"permits_{dep}_qualified.csv", index=False, encoding="utf-8")

    summary = {
        "department": dep,
        "total_entities": int(len(entities)),
        "total_unique_permits": int(len(permits_gold)),
        "mixed_permits_consolidated": int((permits_gold["permit_scope"] == "mixte").sum()),
        "medicosocial_permits_consolidated": int(permits_gold["is_medicosocial_project"].sum()),
        "llm_candidates_total": int(entities["needs_llm_review"].sum()),
        "llm_reclassified": applied_reclassified,
        "llm_confirmed_non_determine": applied_confirmed_non_det,
        "llm_pending_api_key": pending_count,
        "llm_error_fallback": error_count,
        "family_distribution_entities": {
            str(k): int(v) for k, v in entities["family"].value_counts().items()
        },
        "family_distribution_permits": {
            str(k): int(v) for k, v in permits_gold["family"].value_counts().items()
        },
        "classification_layer_distribution": {
            str(k): int(v) for k, v in entities["classification_layer"].value_counts().items()
        },
    }
    summary_path = paths.gold_dir / f"gold_summary_{dep}.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    return entities, permits_gold, summary
