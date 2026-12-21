# Robustesse — Tâche 5 (Partie D)

- Bruit gaussien sur la modalité A normalisée : 0 %, 10 %, 25 %, 50 %, 100 %.
- Modalités masquées aux taux 0 %, 25 %, 50 %, 100 %.
- Décalage disponible : comparaison entre les années 2023 et 2024 du test.
- Incohérence entre modalités : non mesurable sur le test officiel, puisque aucune image n'est présente.

## Résumés

### bruit_modalite_a_resume
- {'graine': 42, 'intensite': 0.0, 'modele': 'unimodal_a', 'rmse': 0.06620722264051437, 'rmse_moyenne': 0.06432585666577022, 'rmse_ecart_type': 0.0020453620641967393}: RMSE 0.0643 ± 0.0020
- {'graine': 42, 'intensite': 0.0, 'modele': 'fusion_simple', 'rmse': 0.06594695895910263, 'rmse_moyenne': 0.06278363863627116, 'rmse_ecart_type': 0.0030543599217940356}: RMSE 0.0628 ± 0.0031
- {'graine': 42, 'intensite': 0.0, 'modele': 'fusion_retenue', 'rmse': 0.061317671090364456, 'rmse_moyenne': 0.06284868717193604, 'rmse_ecart_type': 0.0014394835733517978}: RMSE 0.0628 ± 0.0014
- {'graine': 42, 'intensite': 0.1, 'modele': 'unimodal_a', 'rmse': 0.06823277473449707, 'rmse_moyenne': 0.06607506672541301, 'rmse_ecart_type': 0.002324900121452079}: RMSE 0.0661 ± 0.0023
- {'graine': 42, 'intensite': 0.1, 'modele': 'fusion_simple', 'rmse': 0.06747396290302277, 'rmse_moyenne': 0.06408907969792683, 'rmse_ecart_type': 0.0030297446001255703}: RMSE 0.0641 ± 0.0030
- {'graine': 42, 'intensite': 0.1, 'modele': 'fusion_retenue', 'rmse': 0.06262388080358505, 'rmse_moyenne': 0.06366804987192154, 'rmse_ecart_type': 0.0009165523935063612}: RMSE 0.0637 ± 0.0009
- {'graine': 42, 'intensite': 0.25, 'modele': 'unimodal_a', 'rmse': 0.07306870818138123, 'rmse_moyenne': 0.07273724923531215, 'rmse_ecart_type': 0.002751633486768304}: RMSE 0.0727 ± 0.0028
- {'graine': 42, 'intensite': 0.25, 'modele': 'fusion_simple', 'rmse': 0.07279641181230545, 'rmse_moyenne': 0.07078984628121059, 'rmse_ecart_type': 0.0031191019551598254}: RMSE 0.0708 ± 0.0031
- {'graine': 42, 'intensite': 0.25, 'modele': 'fusion_retenue', 'rmse': 0.06806646287441254, 'rmse_moyenne': 0.06984224170446396, 'rmse_ecart_type': 0.0016739208189828516}: RMSE 0.0698 ± 0.0017
- {'graine': 42, 'intensite': 0.5, 'modele': 'unimodal_a', 'rmse': 0.09129223972558975, 'rmse_moyenne': 0.0943721334139506, 'rmse_ecart_type': 0.002325196819059257}: RMSE 0.0944 ± 0.0023
- {'graine': 42, 'intensite': 0.5, 'modele': 'fusion_simple', 'rmse': 0.09452049434185028, 'rmse_moyenne': 0.09465178102254868, 'rmse_ecart_type': 0.008524306538105365}: RMSE 0.0947 ± 0.0085
- {'graine': 42, 'intensite': 0.5, 'modele': 'fusion_retenue', 'rmse': 0.08882024884223938, 'rmse_moyenne': 0.09175188342730205, 'rmse_ecart_type': 0.006717478685704133}: RMSE 0.0918 ± 0.0067
- {'graine': 42, 'intensite': 1.0, 'modele': 'unimodal_a', 'rmse': 0.20033825933933258, 'rmse_moyenne': 0.1795969307422638, 'rmse_ecart_type': 0.017917469361926182}: RMSE 0.1796 ± 0.0179
- {'graine': 42, 'intensite': 1.0, 'modele': 'fusion_simple', 'rmse': 0.19974173605442047, 'rmse_moyenne': 0.18473728001117706, 'rmse_ecart_type': 0.03306365881746393}: RMSE 0.1847 ± 0.0331
- {'graine': 42, 'intensite': 1.0, 'modele': 'fusion_retenue', 'rmse': 0.24113644659519196, 'rmse_moyenne': 0.20071768760681152, 'rmse_ecart_type': 0.04017249365707613}: RMSE 0.2007 ± 0.0402

### modalite_a_absente_resume
- {'graine': 42, 'taux_absence': 0.0, 'modele': 'unimodal_a', 'rmse': 0.06620722264051437, 'rmse_moyenne': 0.06432585666577022, 'rmse_ecart_type': 0.0020453620641967393}: RMSE 0.0643 ± 0.0020
- {'graine': 42, 'taux_absence': 0.0, 'modele': 'fusion_simple', 'rmse': 0.06594695895910263, 'rmse_moyenne': 0.06278363863627116, 'rmse_ecart_type': 0.0030543599217940356}: RMSE 0.0628 ± 0.0031
- {'graine': 42, 'taux_absence': 0.0, 'modele': 'fusion_retenue', 'rmse': 0.061317671090364456, 'rmse_moyenne': 0.06284868717193604, 'rmse_ecart_type': 0.0014394835733517978}: RMSE 0.0628 ± 0.0014
- {'graine': 42, 'taux_absence': 0.25, 'modele': 'unimodal_a', 'rmse': 0.08509907871484756, 'rmse_moyenne': 0.07971456398566563, 'rmse_ecart_type': 0.0045240365847905506}: RMSE 0.0797 ± 0.0045
- {'graine': 42, 'taux_absence': 0.25, 'modele': 'fusion_simple', 'rmse': 0.09057402610778809, 'rmse_moyenne': 0.0806011234720548, 'rmse_ecart_type': 0.007051907082129489}: RMSE 0.0806 ± 0.0071
- {'graine': 42, 'taux_absence': 0.25, 'modele': 'fusion_retenue', 'rmse': 0.08840472251176834, 'rmse_moyenne': 0.08139678587516148, 'rmse_ecart_type': 0.004958879207600525}: RMSE 0.0814 ± 0.0050
- {'graine': 42, 'taux_absence': 0.5, 'modele': 'unimodal_a', 'rmse': 0.09698525071144104, 'rmse_moyenne': 0.0915879209836324, 'rmse_ecart_type': 0.005022590347854819}: RMSE 0.0916 ± 0.0050
- {'graine': 42, 'taux_absence': 0.5, 'modele': 'fusion_simple', 'rmse': 0.10454781353473663, 'rmse_moyenne': 0.09338742991288503, 'rmse_ecart_type': 0.008108540386787771}: RMSE 0.0934 ± 0.0081
- {'graine': 42, 'taux_absence': 0.5, 'modele': 'fusion_retenue', 'rmse': 0.10282979160547256, 'rmse_moyenne': 0.09457228084405263, 'rmse_ecart_type': 0.0062306839636771146}: RMSE 0.0946 ± 0.0062
- {'graine': 42, 'taux_absence': 1.0, 'modele': 'unimodal_a', 'rmse': 0.11863352358341217, 'rmse_moyenne': 0.11231917639573415, 'rmse_ecart_type': 0.004467898394672523}: RMSE 0.1123 ± 0.0045
- {'graine': 42, 'taux_absence': 1.0, 'modele': 'fusion_simple', 'rmse': 0.130637988448143, 'rmse_moyenne': 0.11632015059391658, 'rmse_ecart_type': 0.010127677334590596}: RMSE 0.1163 ± 0.0101
- {'graine': 42, 'taux_absence': 1.0, 'modele': 'fusion_retenue', 'rmse': 0.13050247728824615, 'rmse_moyenne': 0.11786235372225444, 'rmse_ecart_type': 0.008942785908113255}: RMSE 0.1179 ± 0.0089

### decalage_distribution_resume
- {'graine': 42, 'annee': 2023, 'modele': 'unimodal_a', 'rmse': 0.059297628700733185, 'rmse_moyenne': 0.057040358583132424, 'rmse_ecart_type': 0.0020206336715984517}: RMSE 0.0570 ± 0.0020
- {'graine': 42, 'annee': 2023, 'modele': 'fusion_simple', 'rmse': 0.0581897608935833, 'rmse_moyenne': 0.056177616119384766, 'rmse_ecart_type': 0.0026460615109870356}: RMSE 0.0562 ± 0.0026
- {'graine': 42, 'annee': 2023, 'modele': 'fusion_retenue', 'rmse': 0.052070602774620056, 'rmse_moyenne': 0.05360203981399536, 'rmse_ecart_type': 0.0014706197267515494}: RMSE 0.0536 ± 0.0015
- {'graine': 42, 'annee': 2024, 'modele': 'unimodal_a', 'rmse': 0.07325563579797745, 'rmse_moyenne': 0.07169197251399358, 'rmse_ecart_type': 0.002159940084549234}: RMSE 0.0717 ± 0.0022
- {'graine': 42, 'annee': 2024, 'modele': 'fusion_simple', 'rmse': 0.07376006245613098, 'rmse_moyenne': 0.06951033075650533, 'rmse_ecart_type': 0.003587574777159756}: RMSE 0.0695 ± 0.0036
- {'graine': 42, 'annee': 2024, 'modele': 'fusion_retenue', 'rmse': 0.07034476101398468, 'rmse_moyenne': 0.07186440875132878, 'rmse_ecart_type': 0.0028293945036482913}: RMSE 0.0719 ± 0.0028

- `reports/robustesse_plots/bruit_modalite_a.png`
- `reports/robustesse_plots/modalite_a_absente.png`
