# DermaFusion — Guide Non-Technique (Médecins, CMO, DPO & Qualité)

[English (Tech)](README.md) | [Français (Tech)](README.fr.md) | **Guide Médecins, CMO & DPO**

> **Research Use Only (RUO) — Ce logiciel n'est PAS un dispositif médical (hors marquage CE / FDA).**  
> Il est strictement bloqué pour tout usage clinique autonome (`RESEARCH_PROTOTYPE_BLOCK_DEPLOY`) et ne doit jamais servir à poser un diagnostic médical ou décider d'une prise en charge patient.

---

## 1. Pour les Médecins & Dermatologues

DermaFusion est un **outil de recherche en aide au triage dermoscopique**. Son principe repose sur une règle clinique simple : **ne jamais laisser une IA donner un feu vert rassurant à la légère**.

### Comment fonctionne la décision (3 zones)
- **Rouge (`RED_PRIORITY_DERMATOLOGY`)** : lésion à haut risque ou signal d'alarme prioritaire (ex. forte probabilité, saignement/évolution rapide signalée, croissance du diamètre `>= 3 mm` entre deux visites, ou désaccord majeur entre les deux modèles d'IA).
- **Ambre / Suspect (`AMBER_UNCERTAIN_TELEEXPERTISE`)** : zone d'incertitude nécessitant une **relecture humaine / télé-expertise**. Par sécurité, toute photo de mauvaise qualité (`PREFLIGHT_FAILED`), atypique (`OOD_ABSTAIN`), ou analysée par **un seul modèle actif** (`BRANCH_OFFLINE`) est automatiquement bloquée en Ambre.
- **Vert (`GREEN_LOW_RISK`)** : surveillance simple envisageable *uniquement* si **deux architectures d'IA indépendantes** (`ConvNeXtV2` + `DINOv2`) concordent sur un risque faible, que la photo passe le contrôle qualité, que l'image ressemble à la distribution cutanée connue, et qu'il n'y a aucune alerte longitudinale.

### Ce que le prototype apporte au suivi (`T0 -> T1`)
- **Contrôle qualité préalable (`Preflight`)** : détecte automatiquement les photos floues, trop sombres, surexposées ou trop petites avant même l'analyse IA.
- **Comparaison longitudinale (`T0` vs `T1`)** : compare chaque nouvelle visite à la visite précédente **et** à la visite initiale (`T0`) pour éviter qu'une évolution lente passe inaperçue (croissance en millimètres, augmentation du score de risque, ou dérive visuelle d'aspect).
- **Cas similaires explicables (`CBR`)** : affiche les 5 lésions de référence les plus proches visuellement (avec diagnostic histologique connu et hôpital d'origine) pour aider à contextualiser la décision.

### Exemples visuels des 3 zones (images publiques holdout `CC-0`)

> **Mention Domaine Public, Zéro Fuite & RGPD** : Ces 3 captures utilisent `convnextv2_base_mskcc.onnx` en mode démo bi-branche sur **3 exemples publics anonymisés sous licence `CC-0` (Domaine Public)** issus strictement du jeu de test holdout `MSKCC` (jamais vus à l'entraînement : `ISIC_0000409`, `ISIC_0000397`, `ISIC_0000393`, `Attribution: Anonymous`, `Preflight = PASS` sur les 3). Aucune donnée patient privée n'est hébergée dans le dépôt et rien n'enfreint le RGPD hors ces 3 exemples publics d'illustration.

| Verdict | Exemple Public Holdout `CC-0` | Capture Complète |
|---|---|---|
| **Vert (`GREEN_LOW_RISK`)** | `ISIC_0000409` (`CC-0`, `nevus`, prob. `0.016`, `0` alerte) | ![Vert](docs/assets/ui_green_cc0.png) |
| **Suspect (`AMBER_UNCERTAIN_TELEEXPERTISE`)** | `ISIC_0000397` (`CC-0`, `nevus`, prob. `0.229`, `Preflight = PASS`) | ![Suspect](docs/assets/ui_amber_cc0.png) |
| **Rouge (`RED_PRIORITY_DERMATOLOGY`)** | `ISIC_0000393` (`CC-0`, `melanoma`, prob. `0.782`, `HIGH_ENSEMBLE_DISAGREEMENT`) | ![Rouge](docs/assets/ui_red_cc0.png) |

### Limites cliniques honnêtes
- **Spécificité Green insuffisante** : à `98 %` de sensibilité sur la cohorte tertiaire de **Sydney RPA**, `93–98 %` des lésions bénignes restent orientées vers une relecture humaine. Le modèle mono-image ne trie pas encore de façon autonome les cas bénins.
- **Sous-puissance sur peaux foncées (`Fitzpatrick IV–VI`)** : nos jeux de test externes ne contiennent que **`3` lésions malignes en phototypes `IV–VI`** (`n = 1 836`), interdisant toute garantie statistique d'équité sur peaux foncées à ce stade.
- **Mélanomes *in situ* millimétriques** : sur une photo unique isolée, l'IA ne remplace ni l'examen clinique complet, ni l'historique patient, ni la biopsie.

---

## 2. Pour le CMO & la Direction Médicale

### Pourquoi ce projet s'auto-bloque aujourd'hui (`BLOCK_DEPLOY`)
DermaFusion a été audité sur **152 944 images réelles issues de 5 hôpitaux internationaux** (Barcelone, Vienne/Queensland, MSKCC New York, HIBA Buenos Aires, Sydney RPA) sans aucune fuite de données entre patients ou lésions :
- Sur **4 hôpitaux sur 5**, les modèles atteignent une discrimination élevée (`0,89–0,96` d'AUROC) et une sensibilité supérieure à **98 %**.
- En revanche, sur la cohorte tertiaire de **Sydney RPA** (lésions très difficiles déjà sélectionnées pour excision), aucun modèle mono-image ne franchit simultanément `>= 95 %` de sensibilité et `>= 20 %` de spécificité en zone verte.
- Plutôt que de masquer ce résultat, le système **s'auto-bloque automatiquement** via des règles CI inviolables (*Policy-as-Code*). C'est la preuve d'une gouvernance clinique rigoureuse avant toute démarche réglementaire.

### Prochaines étapes nécessaires avant une étude clinique
1. Constituer une **cohorte prospective multicentrique horodatée** (`T0`, `T+3 mois`, `T+6 mois`) documentant de vraies progressions bénin → malin (absentes des archives publiques ISIC).
2. Réaliser un essai clinique comparatif évaluant l'apport réel du **suivi longitudinal + bi-branche** sur les cas limites (*in situ* millimétriques) et sur une cohorte **Fitzpatrick `IV–VI` statistiquement alimentée**.

---

## 3. Pour le DPO, le RSSI & la Direction Juridique (RGPD & IP)

| Exigence | État actuel dans DermaFusion | Preuve vérifiable |
|---|---|---|
| **Zéro donnée patient privée dans le code** | **Conforme** — aucune donnée clinique privée ni dataset brut n'est stocké dans Git ; seules 3 captures de doc utilisent des vignettes publiques anonymisées `CC-0` (Domaine Public ISIC). | [verify_public_hygiene.py](scripts/verify_public_hygiene.py), [SECURITY.md](SECURITY.md) |
| **Traitement 100 % local (Offline-First)** | **Conforme** — l'application locale tourne sur `127.0.0.1` sans appel cloud, sans télémétrie et sans CDN externe. | [server.py](src/dermatofusion/app/server.py), [index.html](src/dermatofusion/app/static/index.html) |
| **Sécurité applicative web** | **Durcie** — en-têtes `CSP` / `X-Frame-Options: DENY` / `nosniff`, protection anti-XSS, anti-path-traversal, upload plafonné en flux à 25 Mo, SQL paramétré. | [server.py](src/dermatofusion/app/server.py) |
| **Traçabilité & Intégrité** | **Active** — hachage SHA-256 des images/modèles et signature cryptographique Ed25519 des bundles de release. | [manifest.py](src/dermatofusion/bundles/manifest.py) |
| **Propriété Intellectuelle (Dual-Track)** | **Isolée** — séparation stricte entre données/poids exploitables commercialement (`CC-0`/`CC-BY`) et poids académiques non-commerciaux (`NC`). | [provenance.py](src/dermatofusion/provenance.py) |

---

## 4. Maturité Réglementaire (EU MDR / AI Act)

| Jalons Réglementaires | Statut Actuel | Ce qui manque pour une mise sur le marché |
|---|---|---|
| Gouvernance technique & garde-fous algorithmiques | **Implémenté (RUO)** | Intégration dans un SMQ certifié **ISO 13485** |
| Dossier logiciel & gestion des risques | **Partiel (ADRs & tests CI)** | Dossier complet **IEC 62304** (cycle de vie logiciel) & **ISO 14971** (analyse de risques) |
| Conformité RGPD (données de santé Art. 9) | **Architecture locale prête** | **AIPD / DPIA** (Art. 35 RGPD) sur l'environnement hospitalier cible + hébergement HDS si déploiement serveur |
| Évaluation clinique (EU MDR Classe IIa/IIb & AI Act Haut Risque) | **Non démarrée (RUO)** | Investigation clinique prospective, validation post-marché (PMS/PMCF) et audit organisme notifié |
