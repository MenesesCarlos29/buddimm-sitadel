# Architecture & Design Decision Log

This log records the concrete engineering and business decisions taken during the Buddimm Sitadel case study, along with their rationale and trade-offs.

---

## D01 — Medallion layout (`bronze / silver / gold`) + external YAML configuration
- **Decision:** Organize data into `data/bronze/` (immutable raw files), `data/silver/` (cleaned, scope-filtered tables), and `data/gold/` (qualified entities and business patterns), driven by `config/settings.yaml` validated via Pydantic (`src/config.py`).
- **Why:** Reproducibility and reusability. Changing `department: "78"` to another French department in `config/settings.yaml` re-runs the full pipeline without editing Python code.
- **Alternative rejected:** Hardcoding Yvelines paths/URLs inside notebooks or a single monolithic script (fragile and harder to audit).

## D02 — Server-side filtering on the Ministry DiDo API (`?DEP_CODE=eq:78`)
- **Decision:** Download Sitadel CSVs using the Ministry's official DiDo endpoint with `?DEP_CODE=eq:78`, streaming via temporary `.part` files, local caching, a 0.5 s polite delay, and a JSON manifest (`bronze_manifest_78.json`).
- **Why:** Avoids downloading nationwide multi-hundred-MB files when the brief only asks for department 78, prevents partial/corrupted files on network drops, respects source servers, and keeps full provenance (exact URL + UTC timestamp).
- **Alternative rejected:** Downloading full France CSVs manually via browser (heavy, not reproducible via script).

## D03 — Strictly filter `TYPE_DAU == "PC"` (excluding `DP` and `PA`)
- **Decision:** Retain only `Permis de construire` (`PC`), excluding `3,351` `Déclarations préalables` (`DP`) and `26` `Permis d'aménager` (`PA`) present in the raw department-78 CSVs.
- **Why:** The brief explicitly scopes *« permis de construire de logements et de locaux »*. Furthermore, the Ministry presentation note (p. 7) states that `DP` filings cover minor works and are collected less exhaustively than `PC`.
- **Trade-off:** Minor renovations filed under `DP` are excluded; counts are logged transparently in `silver_profile_78.json`.

## D04 — Legal-entity filter (`SIREN_DEM` or `DENOM_DEM` non-null) and strict privacy boundary
- **Decision:** Keep only rows where `SIREN_DEM` or `DENOM_DEM` is populated (`7,067` rows, excluding `17,664` anonymous individual filings). Never enrich any record with natural-person names.
- **Why:** Per the Ministry note (p. 3), Sitadel redacts names and SIREN for natural persons and sole proprietorships (*entreprises individuelles*). Filtering on `SIREN_DEM`/`DENOM_DEM` strictly matches the brief's *personnes morales* scope and GDPR/privacy constraint. In Yvelines (78), `100%` of retained legal-entity rows have a valid 9-digit `SIREN_DEM`.

## D05 — Mixed-permit deduplication (`NUM_DAU` appearing in both `logements` and `locaux`)
- **Decision:** Detect `NUM_DAU` values present in both the `logements` and `locaux` CSVs (`488` mixed permits in department 78), tag them with `is_mixed_permit = True`, and count unique `NUM_DAU` when aggregating permit volumes per entity.
- **Why:** A mixed building (e.g., housing plus commercial or social ground-floor space) legitimately appears in both official tables. Without deduplication, permit counts per entity would be inflated by ~7%.

## D06 — Column curation (34 core columns) & `is_medicosocial_project` signal from Ministry dictionaries
- **Decision:** Drop noisy/irrelevant raw columns (e.g., 50 parcel-reference columns `SEC_CADASTRE1..25` / `NUM_CADASTRE1..25`, individual house annexes such as `I_PISCINE`/`I_GARAGE`) and explicitly keep building-destination columns documented in the official `.xls` dictionaries (`RES_PERS_AGEES`, `RES_HANDICAPES`, `RES_SOCIALE`, `RES_HOTEL_SOCIALE`, `TYPE_SERVICE_PUBLIC`, `NB_LGT_PRET_LOC_SOCIAL`). Combine them into `is_medicosocial_project`.
- **Why:** Even when an applicant hides behind a generic `SCI` (`CJ 6540`, `APE 68.20B`), the building itself may explicitly declare an elderly/disability/social residence or a health/social-action public facility (`TYPE_SERVICE_PUBLIC` in `{3, 4}`). Evaluating the flag across **both** halves of mixed permits (`logements` + `locaux` grouped by `NUM_DAU`) catches `61` additional mixed projects that naive `drop_duplicates(keep="first")` misses, yielding `391` flagged permits across `283` entities in Yvelines.

## D07 — Canonical Parquet storage + human-readable CSV views
- **Decision:** Store canonical Silver (and Gold) tables in Apache Parquet (`data/silver/*.parquet`) using `pyarrow`, and generate mirror CSV views in `data/silver/views/` for quick manual inspection in Excel or VS Code.
- **Why:** Parquet is the data-engineering standard (compact columnar storage, preserves exact dtypes like 9-digit string `SIREN` without stripping leading zeros, fast reads), while CSV views make human review effortless.
- **Note on local environment:** Right after `pip install`, Windows Application Control briefly scanned `pyarrow`'s freshly written `_parquet.pyd` DLL; once scanned, `pyarrow` worked natively with zero issues.


## D08 — Priority-targeted official API enrichment (`recherche-entreprises.api.gouv.fr`) with strict privacy stripping
- **Decision:** Query the French Government's official *Annuaire des Entreprises* API only for a high-value priority cohort (`510` unique SIRENs out of `3,849`: all associations/foundations, all entities with medico-social/health building flags or APE `86/87/88`, HLM candidates, social/health name signals, and recent large SCI non-residential builders), using a 0.25 s polite delay and incremental disk caching (`data/silver/annuaire_cache_78.json`). Explicitly discard the API's `dirigeants` field so zero natural-person names are ever stored.
- **Why:** Respects the brief's polite-rate-limit and privacy rules while confirming `117` official ESS entities, `114` RNA association IDs, and employee-size bands (`tranche_effectif_salarie`) on Buddimm's core target market.
- **Trade-off:** Generic commercial/SCI entities outside the priority cohort were not enriched via API; this scope boundary is explicitly tracked via `api_enriched` and reported honestly.

## D09 — 3-layer cascading qualification (INSEE Rules → Official API → LLM Agent on high-value ambiguities only)
- **Decision:** Classify all `3,849` entities first through deterministic, auditable INSEE `CJ` + `NAF/APE` rules (`R01`–`R10`, `src/rules.py`) combined with official API flags (`est_ess`, `RNA`, `est_service_public`). Leave ambiguous real-estate/holding entities (`CJ 6540/6599`, `APE 68.20B/70.10Z/64.20Z`) as `Non determine`, and flag only the `110` high-value ambiguous entities (`needs_llm_review = True`) for Layer 3 LLM qualification.
- **Why:** Deterministic rules are free, instant, 100% reproducible, and solve `2,172` entities (`56.4%`) cleanly. Reserving the LLM agent strictly for the `110` high-value ambiguous cases (such as `THALES` under `70.10Z`, `MCDONALD'S FRANCE` under `68.20B`, `SEM DE VELIZY`, `KORIAN IMMOBILIER`, and opaque SCIs) keeps cost near zero, prevents hallucinations on unambiguous entities, and enforces strict `Non determine` discipline when evidence is lacking.

## D10 — Strict Pydantic LLM Agent with honesty guardrail + Gold mixed-permit consolidation (`src/agent.py`)
- **Decision:** Implement Layer 3 (`src/agent.py`) with a closed 8-family Pydantic schema (`AgentDecision`), an explicit validator that forces `Non determine` whenever `confidence == "faible"` or `evidence_basis == "insuffisant"`, automatic JSON repair retries, disk caching (`data/gold/llm_cache_78.json`), and plug-and-play support for free cloud APIs (Gemini, Groq) or local Ollama — plus a clean pass-through mode when no API key is configured. In parallel, consolidate Silver's `7,067` permit rows into `6,579` unique `NUM_DAU` rows in `data/gold/permits_78_qualified.parquet` by merging the `488` mixed permits (`logements` + `locaux`).
- **Why:** Prevents double-counting mixed permits in Gold analytics while keeping both housing and non-residential surfaces on the same permit row, and guarantees that plugging in an API key later cleanly updates Gold tables and downstream insights with a single re-run.

## D11 — Grounding INSEE labels inside the Layer 3 LLM prompt & live run results
- **Decision:** Inject official INSEE human labels for ambiguous `APE` and `CJ` codes directly into the Layer 3 LLM prompt (`src/agent.py`), and execute Layer 3 live on all `110` flagged ambiguous entities via Groq (`openai/gpt-oss-120b` for the first 97, transparent fallback to `qwen/qwen3.8-27b` for the final 13 after reaching the 100 RPD free-tier quota; cached in `data/gold/llm_cache_78.json`).
- **Why:** During our 3-entity smoke test, passing raw code `"68.20B"` without its INSEE label caused the LLM to hallucinate `"68.20B = gestion d'activités de santé"` on `SNC ALTA CRP AUBERGENVILLE`. Grounding the prompt with exact INSEE descriptions immediately eliminated that hallucination and yielded `25` meaningful reclassifications (`VERSAILLES HABITAT`, `EMMAUS HABITAT`, `SEM DE VELIZY`, `HABITAT SOCIAL DE CHEVREUSE`, `KORIAN IMMOBILIER`, `PIERVAL SANTE`, `EHPAD BAJT`, `BHM CLINIC`, `MCDONALD'S FRANCE`, `THALES`, etc.) while keeping `85` opaque SCIs honestly in `Non determine`.
