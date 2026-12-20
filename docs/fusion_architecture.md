# Architecture et algorithmes de fusion

Ce document répond à la partie B.3 de la tâche 3. Il décrit l'architecture,
les équations et les algorithmes proposés. Il reste cohérent avec
`docs/fusion_choix.md` : **modèle A tabulaire principal**, **modèle B image
exploratoire** (indicateur grossier), **fusion tardive**. Une variante
intermédiaire à base de GMU [4] est décrite comme évolution possible.

Aucun code n'est modifié par ce document. Les chiffres viennent des données
et du rapport `reports/data_report.json`.

## 1. Schéma d'architecture

### Modèle A : tabulaire (principal)

- Entrées (3 valeurs) : niveau d'eau d'Ablon J, débit amont J, pluie d'Orly J-1.
- Normalisation avec les moyennes et écarts-types du **train seul**.
- Encodeur : MLP `3 → 32 → 32` (ReLU, dropout).
- Tête : `32 → 1`, sortie `ŷ_A` en mètres.
- Dimensions : entrée 3, caché 32, sortie 1. Réglages dans `params.yaml`.

### Modèle B : image (extension exploratoire)

- Ce **n'est pas** un encodeur pré-entraîné. C'est un **indicateur grossier**,
  sans paramètre appris :
  - `s` = part des pixels valides dont le VV est sous le seuil d'eau
    (seuil `seuil_vv_eau` dans `params.yaml`, la fiche de données cite −15 dB) ;
  - `a` = 1 si une image existe pour la date, sinon 0.
- Recouvrement mesuré avec la carte de crue EMSN028 : **11 %**.
  C'est donc une indication de présence d'eau, pas une mesure fine.
- Sortie : `s` dans [0, 1] et l'indicateur de présence `a`.

### Fusion tardive (choix actuel)

- Si `a = 0` (99,75 % des jours) : `ŷ = ŷ_A`.
- Si `a = 1` (seulement les jours avec image) :
  `ŷ = ŷ_A + β · (s − s_ref)`.
- `β` et `s_ref` viennent de `params.yaml`. **Par défaut `β = 0`** : sans
  preuve, la règle ne change rien au modèle A.

### Variante intermédiaire avec GMU [4] (évolution possible)

- À n'activer que si on obtient plus de jours-images, en validation et test.
- Encodeur tabulaire `h_A ∈ R^32`.
- Indicateur image `s` projeté vers `R^32` par une petite couche apprise.
- Module GMU qui mélange les deux vecteurs.
- Tête commune `32 → 1`.

```mermaid
flowchart LR
  subgraph A["Modele A - tabulaire (principal)"]
    X1[niveau J] --> NA[Normalisation train]
    X2[debit J] --> NA
    X3[pluie J-1] --> NA
    NA --> EA[MLP 3-32-32]
    EA --> TA[Tete 32-1]
  end
  subgraph B["Modele B - image (exploratoire)"]
    I[Image Sentinel 1/2<br/>28 scenes] --> EB["Indicateur grossier<br/>seuil VV, sans apprentissage"]
    EB --> SB["s = part d'eau<br/>a = image presente ?"]
  end
  TA --> F{a = 1 ?}
  SB --> F
  F -- non --> OUT["y = y_A"]
  F -- oui --> L["fusion tardive<br/>y = y_A + beta (s - s_ref)"]
  L --> OUT
  EA -. "variante GMU [4]" .-> G["GMU: z = sigma(W [h_A ; h_I])<br/>h = z * h_A + (1-z) * h_I"]
  SB -. "variante GMU [4]" .-> G
  G -.-> OUT
```

## 2. Description formelle et pseudo-algorithmes

### Équations

**Modèle A**

- `x̃ = (x − μ_train) / σ_train`
- `h_A = ReLU(W1 x̃ + b1)`
- `ŷ_A = w_o^T h_A + b_o`

**Modèle B (indicateur figé)**

- `s = (1 / |V|) Σ_{p ∈ V} 1[VV_p < τ]`
  où `V` = pixels valides de l'image, `τ` = seuil d'eau.
- `a = 1` si une image existe pour la date, `0` sinon.

**Fusion tardive**

- `ŷ_t = ŷ_A,t + a_t · β · (s_t − s_ref)`

**GMU [4] (variante future)**

- `h_A ∈ R^d`, `h_I = W_P s ∈ R^d`
- `z = σ(W_z [h_A ; h_I] + b_z)`
- `h = z ⊙ h_A + (1 − z) ⊙ h_I`
- `ŷ = w_o^T h + b_o`

### Algorithme 1 : passe avant de la fusion tardive

```
Algorithme 1 : passe avant
Entree : x_t (3 valeurs), image I_t ou rien,
         parametres appris de A, beta, s_ref, tau
1. x_t <- normaliser(x_t) avec les stats du train
2. h_A <- MLP(x_t)
3. y_A <- Tete(h_A)
4. si I_t existe alors
5.     s <- part des pixels valides avec VV < tau
6.     y <- y_A + beta * (s - s_ref)
7. sinon
8.     y <- y_A
9. retourner y
```

### Algorithme 2 : entraînement du modèle A

```
Algorithme 2 : entrainement
Entree : train, validation, graine de params.entrainement
1. fixer la graine (42 par defaut)
2. calculer mu_train, sigma_train sur le train seul
3. repeter sur les epoques :
4.     tirer des mini-lots du train
5.     y_A <- forward_A(x)
6.     L <- perte(y_A, y)
7.     retropropager, mettre a jour A (Adam + weight decay)
8.     calculer RMSE sur validation
9.     arreter tot si pas d'amelioration (patience)
10. garder le meilleur etat de validation
11. journaliser parametres et metriques (MLflow local, logs/)
12. retourner le modele A
```

## 3) Fonction de perte et pertes auxiliaires

- **Modèle A** : perte principale MSE (ou Huber, réglable dans `params.yaml`),
  plus régularisation L2 (weight decay).
- **Modèle B** : aucun apprentissage, donc aucune perte.
- **Variante GMU future** :
  - perte principale MSE/Huber sur `ŷ` ;
  - perte auxiliaire « indicateur de crue » : BCE avec un label binaire
    dérivé d'un seuil de niveau dans `params.yaml` ;
  - régularisation légère de la porte `z` pour éviter la saturation ;
  - poids `λ_aux` dans `params.yaml`.
- **Honnêteté** : ces pertes auxiliaires ne sont pas évaluables aujourd'hui
  (16 jours image en train, 0 en validation et test). Elles restent au plan.

## 4) Traitement des modalités manquantes et du déséquilibre

- **Image absente 6 362 jours sur 6 378 (99,75 %)**. Le modèle A ne l'utilise
  pas : le problème ne le touche pas.
- **Fusion tardive** : `a = 0` → on renvoie `ŷ_A` tel quel. `a = 1` seulement
  sur 16 jours, tous dans le train.
- **GMU future** :
  - image absente : vecteur « absent » appris, ou porte forcée à 1
    (`h = h_A`) ;
  - modality dropout uniquement sur les jours avec image ;
  - pas de suréchantillonnage des jours image (créerait un biais de crue).
- **Déséquilibre tabulaire mesuré** :
  - pluie nulle 52,9 % des jours → option `log1p` dans `params.yaml` ;
  - débit de 33,9 à 1 212,6 m³/s → normalisation obligatoire ;
  - crue rare : cible ≥ p95 (4,34 m) sur 144 jours train, 139 validation,
    37 test ; cible ≥ 4,5 m sur 49 train, 18 validation, **0 test**.

## 5) Baselines

| Baseline | Principe | Rôle |
|---|---|---|
| Persistance | `ŷ_{t+1} = niveau_t` | plancher sans apprentissage |
| Régression linéaire | 3 entrées normalisées → niveau J+1 | plus petit modèle appris |
| Modèle tabulaire seul | MLP `3-32-32-1` (modèle A) | modèle principal |
| Image seule | `s` (part d'eau) seulement, sur les jours image | **pas une prévision J+1** : 28 images, 17 jours, 0 en validation/test |
| Concaténation | tabulaire + `s` + `a` avec jeton « absent » | ablation : montrer la domination de l'absent |

Toutes utilisent le même découpage, la même graine (`42`) et les mêmes
métriques.

## 6) Protocole d'évaluation

### Métriques

- RMSE et MAE en mètres sur tout le test.
- Erreur sur les pics : RMSE et MAE sur les jours où la cible ≥ p95 (4,34 m),
  en indiquant le nombre de jours concernés.
- Biais moyen en option.

### Protocole 1 : découpage officiel chronologique

- Train 2007-2019 : **4 595** jours.
- Validation 2020-2022 : **1 096** jours.
- Test 2023-2024 : **687** jours.
- Ce que le test contient réellement : max 4,463 m, **aucun jour ≥ 4,5 m**,
  37 jours ≥ p95. Donc pas de vraie crue dans le test officiel.
- Ablations : sans pluie ; sans débit amont ; linéaire vs MLP ;
  normalisation oui/non ; concaténation vs tardive sur les jours image.

### Protocole 2 : « crue non vue » (leave-one-flood-out)

- **But** : tester si le modèle tient sur une crue qu'il n'a jamais vue.
- **Expérience** : on met de côté la crue de **janvier-février 2018**
  (fenêtre du 2018-01-01 au 2018-02-28).
- **Important** : ce protocole **remplace le découpage officiel seulement
  pour cette expérience**. Il ne change pas le découpage de référence.
  On ne compare pas directement ses scores à ceux du protocole 1.
- **Jours concernés (mesurés)** :
  - fenêtre mise de côté = **59 jours** du tableau (0,93 % des 6 378) ;
  - dont 39 jours ≥ p95, 35 jours ≥ 4,5 m, max 5,41 m, médiane 4,60 m ;
  - la fenêtre d'activation Copernicus EMSR265 (24 janvier → 6 février) fait
    14 jours, tous ≥ 4,88 m ;
  - 10 des 16 jours avec image tombent dans cette fenêtre.
- **Rôles des jours** :
  - test = les 59 jours de la fenêtre ;
  - validation = les 1 096 jours officiels 2020-2022 (inchangée) ;
  - train = les 5 223 jours restants (hors fenêtre et hors validation).
- **Conséquence** : le test n'est plus après le train en date. C'est voulu
  pour tester la généralisation à une crue jamais vue.
- **Limite** : dans ce protocole, le train ne garde que 6 jours avec image
  (2016-2017). Le test a 10 jours image, mais on ne peut toujours pas
  entraîner un encodeur image ni calibrer `β` sur validation (0 jour image).
  `β` reste donc à 0 ; on peut seulement regarder si l'indicateur `s` réagit
  pendant la crue.

### Ce qui est honnêtement évaluable aujourd'hui

| Élément | Évaluable ? |
|---|---|
| Persistance, régression linéaire, modèle A | oui, protocole 1 et 2 |
| Ablations tabulaires | oui |
| Concaténation | techniquement oui, mais dominée par le jeton absent |
| Image seule comme prévision J+1 | non (28 images, 17 jours) |
| Fusion tardive avec `β ≠ 0` | non (pas de jour image en validation) |
| GMU | non (16 jours image, tous dans le train) |
| Crue non vue | oui pour le tabulaire via le protocole 2 ; non pour l'image |

## 7) Intégration au pipeline

### Étapes `dvc.yaml` (déjà présentes en commentaire depuis A8)

`alignement` → `fusion` → `entrainement` → `evaluation`.

- `alignement` : lit les sorties des 4 ingestions et construit le tableau
  aligné dans `data/processed/alignment/`.
- `fusion` : ajoute les colonnes image (`s`, `a`) par date dans
  `data/processed/fusion/`.
- `entrainement` : entraîne le modèle A, écrit `models/`.
- `evaluation` : calcule les métriques des deux protocoles, écrit
  `reports/metrics.json` (`cache: false`).

### Modules `src/`

- `src/alignment/alignement.py` : alignement par date + table des features
  image.
- `src/fusion/encodeurs.py` : encodeur tabulaire, indicateur image grossier.
- `src/fusion/fusion.py` : fusion tardive (règle `β`) et GMU (future).
- `src/fusion/tete.py` : tête de régression.
- `src/training/entrainement.py` : boucle d'entraînement, graine, MLflow via
  `src/suivi.py`, early stopping.
- `src/evaluation/evaluation.py` : métriques, ablations, protocole
  leave-one-flood-out, `reports/metrics.json`, MLflow.
- Tous les modules journalisent avec `src/journal.py`.

### Sections `configs/params.yaml`

- `fusion` : dimensions (`d=32`), dropout, `beta` (défaut 0), `s_ref`,
  `seuil_vv_eau`, option GMU désactivée.
- `entrainement` : graine `42` (déjà là), époques, taille de lot, learning
  rate, weight decay, patience, perte.
- `evaluation` : liste des métriques, quantile des pics, fenêtre du
  protocole leave-one-flood-out.
- `mlflow` : déjà là (suivi local `mlruns/`).
- Aucun chemin, seuil ou valeur en dur dans le code.

## 8) Variante intermédiaire GMU [4] (évolution possible)

- **Condition** : avoir assez de jours-images en validation et en test, par
  exemple après avoir téléchargé des scènes 2020-2024 (voir la section
  « Comment lever la limite » de `docs/fusion_choix.md`).
- **Architecture** :
  - `h_A` du modèle tabulaire (`R^32`) ;
  - `h_I = W_P s` (petite projection apprise de l'indicateur image vers `R^32`) ;
  - GMU : `z = σ(W_z [h_A ; h_I] + b_z)`, `h = z ⊙ h_A + (1 − z) ⊙ h_I` ;
  - tête `32 → 1`.
- **Gestion de l'absence** : `h_I` = vecteur « absent » appris, ou porte
  forcée à 1. Modality dropout sur les jours image seulement.
- **Pourquoi plus tard** : avec 16 jours image et 0 en validation/test, la
  porte `z` apprendrait surtout l'absence et un raccourci « crue ». La
  variante n'est pas retenue aujourd'hui.

## 9) Bonus : prototype PyTorch (optionnel, non implémenté)

- **État mesuré** : `torch` n'est pas installé dans l'environnement.
  `scikit-learn` et `lightgbm` non plus.
- **Décision** : le prototype PyTorch est une **option**, pas une obligation.
  Il n'est **pas implémenté maintenant**.
- **Si on le fait plus tard** :
  - ajouter `torch` (roue CPU) à `requirements.txt` ;
  - créer `src/fusion/proto_torch.py` avec une classe `FusionGMU(nn.Module)` ;
  - lancer une passe avant sur un vrai batch : les 16 jours image du tableau
    avec leurs valeurs `s` ;
  - créer `tests/test_proto_fusion.py` avec un mini-batch synthétique
    (pas de données ni réseau en CI) : forme `(N, 1)`, valeurs finies,
    gradient présent.
- **Faisable sur CPU ?** Oui pour un MLP/GMU minuscule (3 → 32 → 32,
  lots de 32). Non pour entraîner un CNN image sur 16 jours et 28 images,
  et pas de GPU dédié.
- **Coût à prévoir** : téléchargement de `torch` CPU (environ 200 Mo) et
  temps CI un peu plus long.
