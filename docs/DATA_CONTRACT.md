# Silver Layer Data Contract (Schema & Provenance)

This document explains **every column** in the Silver layer, **where it comes from**, and **why it was selected** for the Buddimm Sitadel case study.

---

## Table 1 — `data/silver/sitadel_78_pc_pm.parquet`
**Granularity:** 1 row per `(NUM_DAU, source_table)` for `TYPE_DAU == "PC"` and legal entities in department 78 (`7,067` rows representing `6,579` unique permits; `488` mixed permits appear in both `logements` and `locaux`).

### A. Columns kept directly from Sitadel Bronze (34 out of ~142 raw columns)
*(Excluded raw columns: 50 parcel-code columns `SEC_CADASTRE1..25`/`NUM_CADASTRE1..25`, individual-home annexes such as pools/garages/verandas, and detailed room-size splits not needed for entity qualification.)*

| Column(s) | Origin | Why we keep it |
| --- | --- | --- |
| `DEP_CODE`, `DEP_LIBELLE`, `COMM`, `ADR_LOCALITE_TER`, `ADR_CODPOST_TER` | Sitadel Bronze | Geographic verification (department 78) and project site location in Yvelines. |
| `TYPE_DAU`, `NUM_DAU`, `ETAT_DAU` | Sitadel Bronze | Unique permit ID (`NUM_DAU`), permit type (`PC`), and current status code (`2/4/5/6`). |
| `DATE_REELLE_AUTORISATION`, `DATE_REELLE_DOC`, `DATE_REELLE_DAACT`, `AN_DEPOT`, `DPC_AUT` | Sitadel Bronze | Project timeline (authorization, construction start `DOC`, completion `DAACT`, filing year, Sitadel registration month) to measure delays, recent activity, and official missingness rates. |
| `SIREN_DEM`, `SIRET_DEM`, `DENOM_DEM`, `APE_DEM`, `CJ_DEM`, `CODPOST_DEM`, `LOCALITE_DEM` | Sitadel Bronze | Core identity of the legal entity (`personne morale`): 9-digit `SIREN` (normalized), official name, activity code (`APE`), legal form (`CJ`), and headquarters postcode/city. |
| `REC_ARCHI`, `SUPERFICIE_TERRAIN`, `NATURE_PROJET_DECLAREE`, `DESTINATION_PRINCIPALE` | Sitadel Bronze | Project scale and type (architect used, land area, new build vs. works on existing building, main building use). |
| `SURF_HAB_CREEE`, `SURF_LOC_CREEE`, `SURF_PUB_CREEE`, `NB_LGT_TOT_CREES`, `NB_LGT_PRET_LOC_SOCIAL` | Sitadel Bronze (`logements` / `locaux`) | Size of the construction in m² and housing units (including social-housing loan units `NB_LGT_PRET_LOC_SOCIAL`, key signal for *bailleurs sociaux*). |
| `RES_PERS_AGEES`, `RES_HANDICAPES`, `RES_SOCIALE`, `RES_HOTEL_SOCIALE`, `TYPE_SERVICE_PUBLIC` | Sitadel Bronze (`logements` / `locaux`, verified in `.xls` dictionaries) | Building-level flags indicating elderly/disability/social residences or health (`3`) / social-action (`4`) facilities — direct signal for Buddimm's medico-social sector. |

### B. Columns derived in `src/silver.py`

| Column | How it is computed | Why it exists |
| --- | --- | --- |
| `source_table` | `"logements"` or `"locaux"` | Keeps provenance of which Ministry CSV each row originated from. |
| `auth_year` | First 4 digits of `DATE_REELLE_AUTORISATION` | Enables clean yearly volume analysis (2013–2026) and recency filtering. |
| `etat_label` | Mapping of `ETAT_DAU` from `dictionnaire_logements.xls` (`2`→Autorise, `4`→Annule, `5`→Commence, `6`→Termine) | Human-readable status for analysis and reports. |
| `nature_label` | Mapping of `NATURE_PROJET_DECLAREE` (`1`→Nouvelle construction, `2`→Travaux sur existant) | Distinguishes new builds from renovations/extensions. |
| `service_public_label` | Mapping of `TYPE_SERVICE_PUBLIC` from `dictionnaire_locaux.xls` (`3`→Sante, `4`→Action sociale, etc.) | Makes public/collective facility subtypes immediately readable. |
| `is_medicosocial_project` | `True` if any of `RES_PERS_AGEES`, `RES_HANDICAPES`, `RES_SOCIALE`, `RES_HOTEL_SOCIALE` equals `"1"` OR `TYPE_SERVICE_PUBLIC` in `{"3", "4"}` | Flags medico-social/health buildings even when the applicant's legal form is ambiguous (e.g., an `SCI`). |
| `is_mixed_permit` | `True` if `NUM_DAU` appears in both `logements` and `locaux` | Prevents double-counting mixed permits during aggregation. |

---

## Table 2 — `data/silver/entities_78_unique.parquet`
**Granularity:** 1 row per unique legal entity (`entity_key` = 9-digit `SIREN_DEM`, `3,849` entities in department 78). This is the direct input to **Step 4 (Entity Qualification)**.

| Column(s) | How it is computed | Why it exists for Buddimm |
| --- | --- | --- |
| `entity_key`, `siren`, `denom_sitadel`, `ape_sitadel`, `cj_sitadel`, `codpost_dem`, `localite_dem` | Most frequent non-null Sitadel value per `SIREN` | Canonical entity profile before API/LLM qualification. |
| `nb_permits_unique`, `nb_permits_logements`, `nb_permits_locaux` | Unique `NUM_DAU` counts (overall and by table) | Separates one-off builders (1 permit = likely lacking internal real-estate team) from recurrent builders (5+ permits). |
| `first_auth_year`, `last_auth_year` | Min / max `auth_year` across the entity's permits | Identifies recently active organizations vs. dormant historical ones. |
| `total_surf_hab_creee`, `total_surf_loc_creee`, `total_surf_pub_creee`, `total_lgt_crees`, `total_lgt_social` | Sums of created floor area (m²) and housing units (including social housing) | Measures project scale and flags social-housing builders. |
| `nb_medicosocial_projects` | Count of unique permits with `is_medicosocial_project == True` | Highlights entities building health/social/elderly/disability infrastructure. |
| `nb_autorise_without_doc`, `nb_commence`, `nb_termine`, `nb_annule` | Counts of unique permits by `ETAT_DAU` | Tracks execution progress (bearing in mind Sitadel's ~15% DOC / 33% DAACT under-reporting). |
| `sitadel_source_url`, `annuaire_source_url` | Official `data.gouv.fr` URL + `https://annuaire-entreprises.data.gouv.fr/entreprise/{siren}` | Guarantees every output links back to its public primary source (mandatory brief rule). |
