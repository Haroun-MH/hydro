"""Entraînement futur du modèle (squelette A8, non implémenté).

Cette étape entraînera le modèle sur le découpage train et choisira les
réglages sur la validation, avec la graine aléatoire de la section
entrainement de configs/params.yaml. Elle enregistrera les paramètres, les
métriques et les modèles dans MLflow (mlruns/, ignoré par Git) et écrira
les modèles dans models/.
"""
