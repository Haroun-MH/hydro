"""Alignement futur des données par date (squelette A8, non implémenté).

Cette étape réunira le niveau d'eau d'Ablon, la pluie d'Orly et les données
satellite sur une même date, en respectant le découpage train / validation /
test défini dans configs/params.yaml (section validation.decoupage).
Elle produira ses tableaux dans data/processed/alignment/.
"""
