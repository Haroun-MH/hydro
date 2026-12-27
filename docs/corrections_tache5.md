# Corrections Tâche 5 — branche `fix/task5-completion`

Cette branche corrige le code et les tests. **Aucun chiffre de rapport n'a été
régénéré ici** : les données, checkpoints et `mlruns/` vivent sur la machine
du projet. Les artefacts commités restent ceux de `main` jusqu'à la
régénération ci-dessous ; ne mélangez pas anciens et nouveaux chiffres.

## Ce qui a changé et pourquoi

1. **Bug du décalage B (critique)** : B est entraîné sur la cible centrée
   `y − moyenne(y_image)`. Le décalage `decalage_b` est maintenant un buffer
   du modèle, ajouté dans `forward`/`predire_b` et persisté dans chaque
   checkpoint : la sortie de B est toujours en mètres. Corrige la fusion
   retenue assemblée, l'évaluation officielle de B (RMSE ≈ 4,24 m) et les
   valeurs de Shapley (|φ| ≈ 2,3–2,4, artefact du bug). Anciens checkpoints :
   décalage résolu depuis les métadonnées, le rapport ou la moyenne train,
   jamais 0 en silence.
2. **XAI** : booléen du sanity check corrigé, courbes de suppression/insertion
   (fidélité), attribut « aléatoire » vraiment aléatoire (graine fixe),
   Shapley par régime, galerie avec `s`, `a`, prédictions A/B.
3. **`configs/model.yaml`** : hyperparamètres d'entraînement restaurés
   (supprimés sur `main`, le protocole n'était plus reproductible).
4. **CI** : tous les fichiers de tests T5 + smoke test multimodal synthétique
   (forward/backward, modalité manquante). Seul `test_data_quality.py`
   (vraies données) reste hors CI, explicitement.
5. **Robustesse** : corruption de `s` (bruit, saturation, outliers), courbe
   B absente tracée et rapportée, incohérence mesurée en permutant `s` entre
   les 15 jours image du train.
6. **Ablations** : ré-entraînement isolé des variantes (sans modality
   dropout, sans pertes auxiliaires, encodeurs figés/affinés), 3 graines ;
   le tableau utilise l'artefact ré-entraîné s'il existe, sinon proxy étiqueté.
7. **Optimisation appliquée** : ré-entraînement des meilleurs
   hyperparamètres (validation seule) vers `models/optimises/` + YAML
   effectif par configuration. Attention : si `cache_a` diffère de
   `configs/model.yaml`, le chargement doit utiliser le YAML effectif.
8. **Sélection** : la décision n'utilise plus le RMSE test (validation 40 %,
   robustesse 25 %, complexité 15 %, latence 20 %) ; test rapporté seulement.
   Ensemble des 3 graines livré avec manifeste, chemins relatifs, model card
   avec performances par régime/année et hash de `dvc.lock`.
9. **Pipeline** : étape DVC `alignement` produisant le tableau
   d'entraînement, déclarations `metrics:`/`plots:`, commandes
   multiplateformes (`python -m …`), DataLoader + shuffle + augmentation
   re-tirée à chaque époque dans l'entraînement.
10. **Cohérence** : `python -m src.evaluation.coherence configs/params.yaml`
    échoue tant que les rapports commités se contredisent (beta, RMSE,
    chemins absolus). C'est la porte à passer après régénération.
11. **Évaluation** : bootstrap par blocs mobiles (14 jours, jours
    autocorrélés), correction de Holm, Wilcoxon par graine en plus de la
    prédiction moyennée. Note : avec Holm, les p bruts actuels
    (0,0176 / 0,0462) deviennent 0,0528 / 0,0924 — plus significatifs à 0,05.

## Régénération sur la machine du projet (ordre et durées estimées)

Modèles minuscules (≈1 200 paramètres, 4 595 lignes train, CPU) : chaque
entraînement prend des secondes à ~1 minute. Estimations prudentes, MLflow
et écritures comprises.

```powershell
# 0. Tests d'abord (torch présent localement) — ~1-3 min
pytest tests/test_centrage_b.py tests/test_xai.py tests/test_robustesse.py `
  tests/test_ablations.py tests/test_optimisation.py `
  tests/test_selection_modele.py tests/test_evaluation_rigoureuse.py `
  tests/test_coherence.py tests/test_modeles.py tests/test_training.py `
  tests/test_dataset.py -q
ruff check .

# 1. Sauvegarder les anciens checkpoints/rapports avant écrasement
#    (copier models/ et reports/ dans un dossier daté)

# 2. Ré-entraîner B et la fusion retenue avec le décalage corrigé — ~2-5 min
python -m src.training.unimodal_b configs/params.yaml
python -m src.training.fusion_retenue configs/params.yaml
python -m src.evaluation.comparaison configs/params.yaml

# 3. Ablations ré-entraînées isolément (4 variantes x 3 graines) — ~5-15 min
python -m src.evaluation.ablations configs/params.yaml --reentrainer

# 4. Appliquer les meilleurs hyperparamètres Optuna (validation seule)
#    ~5-15 min. Puis décider : copier models/optimises/*.pt vers models/
#    (sauvegarde T4 d'abord) OU garder les checkpoints T4. Ne pas mélanger.
python -m src.optimisation.optimisation configs/params.yaml --appliquer-meilleurs

# 5. Re-geler les prédictions puis ré-évaluer — ~1-3 min
python -m src.evaluation.predictions configs/params.yaml
python -m src.evaluation.evaluation_rigoureuse configs/params.yaml

# 6. Tableaux et études — ~2-5 min
python -m src.evaluation.ablations configs/params.yaml
python -m src.evaluation.robustesse configs/params.yaml
python -m src.evaluation.xai configs/params.yaml

# 7. Sélection finale + model card — ~1 min
python -m src.evaluation.selection_modele configs/params.yaml

# 8. Porte de cohérence : doit passer (code 0) avant le rapport
python -m src.evaluation.coherence configs/params.yaml

# 9. Rapport PDF régénéré depuis les nouveaux artefacts — ~1 min
python -m src.evaluation.rapport_tache5 configs/params.yaml
```

Total estimé : **environ 20 à 45 minutes** sur CPU, tests compris, hors
téléchargement de données. L'étape DVC `alignement` est optionnelle pour la
validation : ne régénérez le tableau officiel qu'après avoir confirmé
l'unité du débit Sainte-Assise (`facteur_debit_m3s`, supposé l/s → m³/s) et
comparé le tableau produit à l'actuel (lignes, trous, valeurs).

## Checklist de validation (VS Code)

- [ ] Diff de la branche relu fichier par fichier ; `main` intact.
- [ ] Tests ci-dessus verts localement (les tests torch n'ont pas pu tourner
      dans l'environnement de correction).
- [ ] `reports/unimodal_b.json` : RMSE officiel en centimètres, plus ≈ 4,24 m.
- [ ] `reports/xai_t5.json` : |φ| en centimètres ; sanity check cohérent.
- [ ] Ablations : statut « mesuré (ré-entraîné isolément) » sur les 4 lignes.
- [ ] Sélection : score sans RMSE test ; manifeste d'ensemble présent.
- [ ] `coherence` passe (code 0) ; sinon lire ses messages, ne pas éditer
      les chiffres à la main.
- [ ] Rapport PDF régénéré et relu (Holm, sélection, ablations).
- [ ] Seulement ensuite : merge vers `main`.
