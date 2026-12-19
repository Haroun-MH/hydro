# Lance toutes les etapes du pipeline declarees dans dvc.yaml.
# (Necessite "make" ; sans make, lancer directement : dvc repro)
pipeline:
	dvc repro

.PHONY: pipeline
