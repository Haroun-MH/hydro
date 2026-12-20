# Étude bibliographique — fusion multimodale

Ce document prépare la partie B.1 de la tâche 3. Il ne code rien : il résume
la littérature sur la fusion de plusieurs sources de données (modalités).
Toutes les références `[1]` à `[9]` sont celles du PDF de consigne.

## 1. Contexte du projet

Le but est de prévoir le niveau d'eau de la Seine à Ablon. On dispose de
plusieurs sources :

- le niveau d'eau mesuré par Hub'Eau ;
- la pluie quotidienne de Météo-France à Orly ;
- des images satellite Sentinel-1 et Sentinel-2 ;
- des cartes de crue Copernicus.

Chaque source voit une partie du problème. Aucune ne suffit seule.
La fusion multimodale cherche à combiner ces sources pour mieux prévoir.

## 2. Les trois familles de fusion

### Fusion précoce (early fusion)

On rassemble les données dès l'entrée. On construit un seul tableau ou un
seul tenseur, puis un seul modèle apprend dessus.

- Avantage : simple, peu de pièces mobiles.
- Limite : il faut des données alignées, au même pas de temps.

### Fusion tardive (late fusion)

Chaque modalité a son propre modèle. On combine les prédictions à la fin
(moyenne pondérée, vote, règle de décision).

- Avantage : robuste quand une modalité manque.
- Limite : les interactions fines entre modalités sont perdues.

### Fusion intermédiaire (intermediate fusion)

Chaque modalité est d'abord encodée. Les représentations obtenues sont
fusionnées au milieu du réseau, puis une tête commune produit la prédiction.

- Avantage : bon compromis entre spécialisation et interactions.
- Limite : plus complexe à régler, demande plus de données.

## 3. Mécanismes de fusion

Du plus simple au plus riche :

- **Concaténation** : on colle les vecteurs côte à côte.
- **Somme ou produit pondérés** : on combine avec des poids fixes ou appris.
- **GMU** (Gated Multimodal Unit) : une porte apprend la part de chaque
  modalité à garder.
- **FiLM** : une modalité module l'autre avec une échelle et un décalage.
- **TFN** : produit tensoriel complet entre modalités, pour capter toutes
  les interactions.
- **LMF** : version compacte de TFN, à faible rang, donc bien moins coûteuse.
- **Attention croisée** : une modalité interroge les éléments utiles de
  l'autre (Transformer multimodal).
- **Goulots d'attention** : l'échange entre modalités passe par quelques
  jetons seulement, pour limiter le bruit et le coût.
- **CLIP** : apprentissage contrastif d'un espace commun image-texte.
- **Graphes** : les modalités sont des nœuds reliés par des arêtes ; la
  fusion suit la structure du graphe.

Deux mécanismes supplémentaires (pooling bilinéaire MCB/MFB et fusion par
graphes) sont cités dans les références complémentaires, hors PDF.

## 4. Tableau comparatif

| Approche | Principe | Avantages | Limites | Conditions d'usage et réf. |
|---|---|---|---|---|
| Fusion précoce | Tout est mis ensemble en entrée, un seul modèle apprend. | Simple, rapide, peu de code. | Exige des données alignées et de même pas de temps ; une modalité bruitée peut gêner. | Peu de modalités, bien alignées, même format. Réf. [1] |
| Fusion tardive | Un modèle par modalité, puis combinaison des prédictions. | Robuste aux modalités manquantes ; facile à diagnostiquer. | Rate les interactions fines ; dépend de la qualité de chaque modèle. | Modalités très différentes ou disponibles à des moments différents. Réf. [1] |
| Fusion intermédiaire | Chaque modalité est encodée, puis les représentations sont fusionnées. | Bon compromis ; apprend les interactions sans tout mélanger. | Plus complexe à régler ; demande plus d'exemples. | Modalités hétérogènes (tableau + image) avec assez de données. Réf. [1] |
| Concaténation / somme-produit pondérés | On colle les vecteurs, ou on les combine avec des poids. | Très simple ; bonne base de comparaison. | Interaction limitée ; poids parfois arbitraires. | Première référence avant un mécanisme plus coûteux. Réf. [1] |
| GMU | Une porte apprise règle la part de chaque modalité. | S'adapte au contexte ; portes lisibles. | Fusion au niveau vecteur ; moins fin que l'attention. | Quand l'utilité d'une modalité varie selon la situation. Réf. [4] |
| FiLM | Une modalité produit une échelle et un décalage pour moduler l'autre. | Conditionnement léger et efficace. | Il faut choisir qui module qui. | Quand une modalité sert de contexte à une autre. Réf. [5] |
| TFN | Produit tensoriel entre modalités : toutes les interactions. | Interactions riches, y compris entre trois modalités. | Coût mémoire élevé. | Peu de modalités, interactions importantes, moyens de calcul suffisants. Réf. [2] |
| LMF | Approxime le tenseur de TFN par des facteurs de faible rang. | Coût très réduit pour des interactions proches de TFN. | Choix du rang ; approximation. | Beaucoup d'exemples et besoin de maîtriser le coût. Réf. [3] |
| Attention croisée | Une modalité interroge l'autre par attention. | Cible les dépendances utiles ; gère des séquences non alignées. | Coût quadratique ; réglage délicat. | Relations localisées dans le temps ; séries non alignées. Réf. [6] |
| Goulots d'attention | L'échange entre modalités passe par peu de jetons. | Moins de bruit et de calcul qu'une attention complète. | Dépend du nombre de jetons choisi. | Grandes entrées (images, audio) et budget de calcul limité. Réf. [7] |
| CLIP | Espace commun image-texte appris par contraste. | Représentations transférables ; encodeur image réutilisable. | Dépend du pré-entraînement image-texte ; biais des données web. | Réutiliser un encodeur visuel pré-entraîné. Réf. [8] |
| Suivi d'expériences (MLOps) | Journaliser paramètres, métriques et versions de chaque essai. | Comparaison honnête des approches ; reproductibilité. | Demande une discipline d'outils et de nommage. | Dès qu'on compare plusieurs fusions. Réf. [9] |

## 5. Difficultés

- **Hétérogénéité** : un tableau quotidien, une image raster et une carte
  vectorielle n'ont ni le même format ni la même unité.
- **Alignement** : les dates, les zones et les résolutions ne coïncident pas
  exactement. Il faut choisir une règle d'alignement.
- **Modalités manquantes** : une image peut manquer à une date. La fusion
  doit rester possible avec une source absente.
- **Déséquilibre** : une modalité facile ou bruitée peut écraser les autres
  pendant l'apprentissage.
- **Coût** : images et tenseurs demandent beaucoup de mémoire et de temps.
- **Interprétabilité** : il est difficile de dire quelle modalité a déclenché
  une prédiction.

## 6. Synthèse pour notre projet

Les chiffres ci-dessous sont ceux mesurés dans le pipeline actuel :

- tableau d'entraînement : **6 378 lignes** ;
- images satellite : **28 scènes** Sentinel-1 et Sentinel-2 ;
- cartes de crue : **9 cartes** ;
- **4 images** ont **60 à 66 % de pixels nodata** (zones sans donnée).

Conséquences pour le choix de fusion :

- peu d'exemples (6 378 lignes) : un modèle très lourd est risqué ;
- les images sont rares et partiellement vides : la fusion doit accepter
  une modalité absente ou de mauvaise qualité ;
- commencer simple (concaténation ou fusion tardive) donne une base honnête ;
- passer ensuite à une fusion intermédiaire (GMU, FiLM, attention) seulement
  si les données alignées le justifient ;
- chaque essai sera tracé (paramètres et métriques) pour comparer les
  approches de façon reproductible.

## 7. Références du PDF

- **[1]** T. Baltrusaitis, C. Ahuja, L.-P. Morency. *Multimodal Machine
  Learning: A Survey and Taxonomy*. IEEE TPAMI, vol. 41, no. 2, 2019.
  DOI : 10.1109/TPAMI.2018.2798607. https://arxiv.org/abs/1705.09406
- **[2]** A. Zadeh, M. Chen, S. Poria, E. Cambria, L.-P. Morency. *Tensor
  Fusion Network for Multimodal Sentiment Analysis*. EMNLP, 2017.
  DOI : 10.18653/v1/D17-1115. https://aclanthology.org/D17-1115/
- **[3]** Z. Liu, Y. Shen, V. B. Lakshminarasimhan, P. P. Liang, A. Zadeh,
  L.-P. Morency. *Efficient Low-rank Multimodal Fusion with
  Modality-Specific Factors*. ACL, 2018. DOI : 10.18653/v1/P18-1209.
  https://aclanthology.org/P18-1209/
- **[4]** J. Arevalo, T. Solorio, M. Montes-y-Gómez, F. A. González. *Gated
  Multimodal Units for Information Fusion*. ICLR Workshop, 2017.
  https://arxiv.org/abs/1702.01992
- **[5]** E. Perez, F. Strub, H. de Vries, V. Dumoulin, A. Courville. *FiLM:
  Visual Reasoning with a General Conditioning Layer*. AAAI, 2018.
  DOI : 10.1609/aaai.v32i1.11671. https://arxiv.org/abs/1709.07871
- **[6]** Y.-H. H. Tsai, S. Bai, P. P. Liang, J. Z. Kolter, L.-P. Morency,
  R. Salakhutdinov. *Multimodal Transformer for Unaligned Multimodal
  Language Sequences*. ACL, 2019. DOI : 10.18653/v1/P19-1656.
  https://aclanthology.org/P19-1656/
- **[7]** A. Nagrani, S. Yang, A. Arnab, A. Jansen, C. Schmid, C. Sun.
  *Attention Bottlenecks for Multimodal Fusion*. NeurIPS, 2021.
  https://arxiv.org/abs/2107.00135
- **[8]** A. Radford, J. W. Kim, C. Hallacy, A. Ramesh, G. Goh, S. Agarwal,
  G. Sastry, A. Askell, P. Mishkin, J. Clark, G. Krueger, I. Sutskever.
  *Learning Transferable Visual Models From Natural Language Supervision*.
  ICML, 2021. https://arxiv.org/abs/2103.00020
- **[9]** D. Kreuzberger, N. Kühl, S. Hirschl. *MLOps: Overview, Definition,
  and Architecture*. IEEE Access, vol. 11, 2023.
  DOI : 10.1109/ACCESS.2023.3262138. https://arxiv.org/abs/2205.02302

## Références complémentaires (hors PDF)

Ces travaux ne font pas partie des `[1]` à `[9]` du PDF. Ils sont cités ici
parce qu'ils complètent deux mécanismes du cours.

- **MCB** : A. Fukui, D. H. Park, D. Yang, A. Rohrbach, T. Darrell,
  M. Rohrbach. *Multimodal Compact Bilinear Pooling for Visual Question
  Answering and Visual Grounding*. EMNLP, 2016.
  DOI : 10.18653/v1/D16-1044. https://aclanthology.org/D16-1044/
- **MFB** : Z. Yu, J. Yu, J. Fan, D. Tao. *Multi-modal Factorized Bilinear
  Pooling with Co-Attention Learning for Visual Question Answering*.
  ICCV, 2017. DOI : 10.1109/ICCV.2017.202. https://arxiv.org/abs/1708.01471
- **Graphes** : A. Zadeh, P. P. Liang, S. Poria, E. Cambria, L.-P. Morency.
  *Multimodal Language Analysis in the Wild: CMU-MOSEI Dataset and
  Interpretable Dynamic Fusion Graph*. ACL, 2018.
  DOI : 10.18653/v1/P18-1208. https://aclanthology.org/P18-1208/
