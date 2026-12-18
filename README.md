# Qualification des permis de construire Sitadel — Yvelines (78)

Prototype de pipeline data et d'agent de qualification conçu pour le cas métier **Buddimm** (direction immobilière externalisée pour les associations médico-sociales, les structures de l'ESS et les bailleurs sociaux).

> **Livrable principal (note de 2 pages max) :** [`reports/note_sitadel_buddimm.pdf`](reports/note_sitadel_buddimm.pdf)  
> **Journal des décisions d'ingénierie :** [`docs/DECISIONS.md`](docs/DECISIONS.md) · **Contrat de données :** [`docs/DATA_CONTRACT.md`](docs/DATA_CONTRACT.md)

---

## 1. Périmètre et garanties de conformité

* **Périmètre exact :** permis de construire (`TYPE_DAU == "PC"`) de **logements** et de **locaux** dans les **Yvelines (`78`)**, uniquement pour les **personnes morales**.
* **Données 100 % publiques et traçables :** chaque ligne qualifiée renvoie vers sa source publique officielle (`data.gouv.fr` / API SDES DiDo + fiche `annuaire-entreprises.data.gouv.fr/entreprise/{siren}`).
* **Respect strict de la vie privée :** aucun particulier (exclu dès la couche Silver) et **aucun nom de personne physique** collecté ni stocké (le champ `dirigeants` de l'API officielle est explicitement supprimé dès le parsing, vérifié par test unitaire).
* **Cadence polie :** téléchargements filtrés côté serveur (`?DEP_CODE=eq:78`), délais de `0,25 s` à `0,5 s` entre requêtes, et mise en cache locale sur disque.
* **Discipline d'honnêteté :** toute entité sans preuve fiable (notamment les SCI patrimoniales opaques) reste explicitement classée **`Non determine`**.

---

## 2. Architecture (Medallion + Cascade 3 couches)

Le pipeline est piloté par [`config/settings.yaml`](config/settings.yaml) (validé par Pydantic dans `src/config.py`) : changer le code département permet de relancer tout le traitement sur un autre territoire sans modifier le code Python.

```text
config/settings.yaml
        │
        ▼
[1. BRONZE]  scripts/01_download_bronze.py
             Téléchargement DiDo filtré (?DEP_CODE=eq:78) + docs officielles + manifeste JSON
        │
        ▼
[2. SILVER]  scripts/02_build_silver.py
             Filtre PC + personnes morales, consolidation des 488 permis mixtes (logements+locaux),
             extraction des signaux bâtiment médico-sociaux -> Parquet + vues CSV
        │
        ▼
[3. REGLES + API]  scripts/03_qualify_rules_api.py
             Couche 1 : Règles déterministes INSEE (CJ + NAF/APE) sur 3 849 SIREN
             Couche 2 : API officielle Annuaire des Entreprises sur 510 SIREN prioritaires
                        (confirmation ESS, RNA, tranche d'effectif, zéro dirigeant stocké)
        │
        ▼
[4. AGENT IA + GOLD]  scripts/04_run_llm_agent.py
             Couche 3 : Agent LLM contraint (Pydantic AgentDecision + garde-fou `Non determine`
                        + boucle de réparation JSON) ciblé sur les 110 entités ambiguës à forte valeur
             Sorties Gold : entities_78_qualified.parquet + permits_78_qualified.parquet
        │
        ▼
[5. INSIGHTS & VISUELS]  scripts/05_generate_patterns.py
             6 tables métier dans data/gold/insights/ + 3 graphiques dans reports/figures/
```

---

## 3. Principaux résultats sur les Yvelines (78)

* **Entonnoir audité :** `28 108` lignes brutes (`20 264` logements + `7 844` locaux) → `24 731` PC → `7 067` lignes personnes morales → **`6 579` permis uniques (`2013–2026`, après consolidation de `488` permis mixtes)** portés par **`3 849` personnes morales uniques** (`0,0 %` SIREN manquant).
* **Piège réel détecté sur les permis mixtes :** consolider `logements` + `locaux` par `NUM_DAU` a révélé **61 permis médico-sociaux supplémentaires** dont le signal (`TYPE_SERVICE_PUBLIC = 3/4`) n'était présent que côté `locaux` (total réel : **391 PC médico-sociaux** chez `283` entités).
* **Validation API officielle (`510` SIREN prioritaires) :** **117 structures ESS** et **114 identifiants RNA** confirmés officiellement.
* **Agent IA Couche 3 (`110/110` entités ambiguës traitées, `0` erreur) :** exécuté en direct via Groq (`openai/gpt-oss-120b`, avec bascule transparente sur `qwen/qwen3.8-27b` pour les 13 dernières après atteinte du quota gratuit 100 req/j). Résultat : **25 entités à forte valeur reclassifiées** (ex. `VERSAILLES HABITAT`, `EMMAUS HABITAT`, `SEM DE VELIZY`, `HABITAT SOCIAL DE CHEVREUSE` → *Bailleur social* ; `KORIAN IMMOBILIER`, `PIERVAL SANTE`, `EHPAD BAJT`, `BHM CLINIC` → *Santé / Médico-social* ; `MCDONALD'S FRANCE`, `IMMALDI`, `THALES`, `AMAZON FRANCE TRANSPORT` → *Entreprise*) et **85 SCI opaques confirmées honnêtement `Non determine`**.

![Répartition des personnes morales et des permis par famille](reports/figures/01_repartition_familles_yvelines.png)

### Patterns métier clés pour Buddimm

1. **Acteurs ponctuels vs récurrents :** les **49 bailleurs sociaux** déposent **367 PC** (moyenne **7,5 PC/entité**, seulement `26,5 %` à 1 seul PC), tandis que **`71,6 %` des associations/ESS (autres)** et **`48,9 %` des associations médico-sociales** n'ont déposé qu'**un seul PC** sur la période — profil type ayant besoin d'une direction immobilière externalisée (ex. `MAISON MADELEINE`, Magny-les-Hameaux, 1–2 salariés, 1 projet mixte médico-social de `1 228 m²` / 16 logements autorisé en sept. 2024).
2. **Le médico-social « caché » hors statut associatif :** sur **391 PC à signal médico-social/santé**, seuls **60 (`15,3 %`)** sont déposés par une association médico-sociale ; le reste est porté par des collectivités (`123`), acteurs santé publics/privés (`91`), promoteurs (`45`), **SCI/foncières `Non déterminé` (`40`)**, entreprises (`18`) et bailleurs (`14`).
3. **Shortlist active 2022–2026 & pôles communaux :** **160 PC cibles actifs** (`111` d'associations/ESS), **24 PC associatifs 2022–2024 sans DOC** (signal à vérifier compte tenu de la sous-déclaration Sitadel : `41,8 %` d'absence globale de DOC), concentrés sur **Versailles (`34`)**, **Mantes-la-Jolie (`27`, dont `14` récents)**, **Saint-Germain-en-Laye (`23`)**, **Poissy (`20`)**, **Plaisir (`20`)** et **Les Mureaux (`16`)**.

![Patterns métier Buddimm](reports/figures/02_cible_buddimm_frequence_effectifs.png)

![Dynamique annuelle et pôles communaux](reports/figures/03_dynamique_et_hotspots_yvelines.png)

---

## 4. Structure du dépôt

```text
buddimm-sitadel/
├── config/settings.yaml              # Périmètre (dép. 78, PC, PM) & URLs officielles
├── src/
│   ├── config.py                     # Validation Pydantic de la configuration
│   ├── download.py                   # Couche Bronze (DiDo filtré, cache, manifeste)
│   ├── silver.py                     # Nettoyage Silver, déduplication, profilage
│   ├── enrichment.py                 # Couche 2 : API Annuaire des Entreprises (sans dirigeants)
│   ├── rules.py                      # Couche 1 : Règles déterministes INSEE CJ/NAF
│   ├── agent.py                      # Couche 3 : Agent LLM Pydantic + consolidation Gold
│   └── patterns.py                   # 6 tables d'insights métier + 3 graphiques
├── scripts/
│   ├── 01_download_bronze.py
│   ├── 02_build_silver.py
│   ├── 03_qualify_rules_api.py
│   ├── 04_run_llm_agent.py
│   └── 05_generate_patterns.py
├── data/gold/insights/               # 6 tables CSV d'analyse + JSON KPIs (zéro donnée perso)
├── docs/                             # DECISIONS.md, DATA_CONTRACT.md, docs Sitadel
├── reports/
│   ├── note_sitadel_buddimm.pdf      # Note de synthèse (2 pages max)
│   └── figures/                      # Graphiques haute résolution
├── tests/test_rules.py               # 10 tests unitaires (règles, vie privée, garde-fou IA, mixtes)
├── .env.example                      # Configuration optionnelle de la clé LLM (Gemini/Groq/Ollama)
└── requirements.txt
```

---

## 5. Reproduire le pipeline

```bash
# 1. Créer et activer l'environnement virtuel
python -m venv .venv
# Windows PowerShell :
.\.venv\Scripts\Activate.ps1
# Linux / macOS :
# source .venv/bin/activate

pip install -r requirements.txt

# 2. Exécuter les étapes dans l'ordre (avec cache disque intégré)
python scripts/01_download_bronze.py
python scripts/02_build_silver.py
python scripts/03_qualify_rules_api.py

# Optionnel : copier .env.example vers .env et renseigner GEMINI_API_KEY ou GROQ_API_KEY
# pour exécuter l'agent LLM sur les 110 cas ambigus (sinon mode pass-through transparent)
python scripts/04_run_llm_agent.py

python scripts/05_generate_patterns.py

# 3. Lancer la suite de tests unitaires
python -m pytest -v
```

---

## 6. Limites connues et pistes d'évolution

* **Limites :** `42,9 %` d'entités restent `Non determine` (SCI patrimoniales opaques sans bénéficiaire effectif public) ; `41,8 %` de DOC et `68,1 %` de DAACT manquantes dans Sitadel ; quelques faux positifs mineurs sur `TYPE_SERVICE_PUBLIC = 4` / `APE 88.x` (lieux cultuels ou OGEC périscolaires) et quelques reclassements LLM de confiance « moyenne » à auditer (`IMMO SERVICES PLUS`, `BABILOU IMMO`).
* **Pistes :** évaluation humaine sur un échantillon annoté des 110 décisions LLM, croisement avec la base publique **FINESS** (établissements sanitaires et médico-sociaux) et les avis **BOAMP** pour identifier l'exploitant final derrière les promoteurs et SCI.
