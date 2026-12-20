"""Évaluation future du modèle (squelette A8, non implémenté).

Cette étape calculera les métriques sur le découpage test (défini dans
validation.decoupage de configs/params.yaml), écrira reports/metrics.json
et journalisera les résultats dans MLflow (mlruns/, ignoré par Git) avec
les réglages de la section evaluation.
"""
