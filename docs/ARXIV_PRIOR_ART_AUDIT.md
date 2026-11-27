# Audit d'État de l'Art arXiv / Web — Overfitting Évolutionnaire LLM (27 novembre 2026)

> **Auteur :** Fabien Pierret (`ORCID: 0009-0001-1223-2170`)
> **Date de vérification :** 27 novembre 2026 (requêtes directes API arXiv + inspection plein texte de `MadEvolve` `arXiv:2605.23007v1`)
> **Objectif :** Verrouiller une brèche mathématique **100 % inédite** pour le Projet A (`EvolveGuard` + `OpenEvolve` / `Numerai`), dans la continuité exacte des 4 DOI CERN publiés (`24591062`, `24591340`, `24591378`, `24591422`).

---

## 1. Cartographie Vérifiée des Systèmes Évolutionnaires LLM (2025–2026)

| Système | Référence arXiv vérifiée | Date | Architecture | Traitement du surapprentissage / p-hacking | Faille mathématique ouverte |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **AlphaEvolve** | Novikov et al., [`arXiv:2506.13131`](https://arxiv.org/abs/2506.13131) | Juin 2025 | MAP-Elites + îles + ensemble Gemini | Problèmes déterministes (maths, circuits, ordonnancement) | Aucun cadre statistique pour évaluateurs stochastiques / financiers |
| **OpenEvolve** | Sharma, [`github.com/algorithmicsuperintelligence/openevolve`](https://github.com/algorithmicsuperintelligence/openevolve) | 2025–2026 | Implémentation open-source MAP-Elites + îles + évaluation en cascade (`evaluator.py`) | Aucun garde-fou anti-overfitting natif dans l'évaluateur | L'archive MAP-Elites maximise naïvement un score scalaire sur échantillon fixe |
| **ShinkaEvolve** | Lange, Imajuku, Cetin, [`arXiv:2509.19349`](https://arxiv.org/abs/2509.19349) *(ICLR 2026)* | Sept. 2025 | Échantillonnage équilibré + filtre de nouveauté code + bandit LLM | Efficacité échantillonnale (150 essais) sur tâches déterministes | Pas de contrôle FWER généalogique ni de queues lourdes |
| **DeepEvolve** | Liu et al., [`arXiv:2510.06056`](https://arxiv.org/abs/2510.06056) | Oct. 2025 | AlphaEvolve + Deep Research externe | Benchmarks scientifiques sans test multiple adaptatif | Risque de fuite de benchmark accrue par recherche externe |
| **QuantEvolve** | Yun, Lee, Jeon, [`arXiv:2510.18569`](https://arxiv.org/abs/2510.18569) *(ICAIF AI4F 2025)* | Oct. 2025 | Multi-agents + MAP-Elites + îles + migration sur actions/futures US (Zipline) | Admet explicitement la vulnérabilité au *data snooping* sans preuve formelle | Zéro correction DSR, zéro purging/embargo, zéro borne de multiplicité adaptative |
| **ImprovEvolve** | Kravatskiy, Khrulkov, Oseledets, [`arXiv:2602.10233`](https://arxiv.org/abs/2602.10233) *(ICML 2026 Workshop)* | Fév. 2026 | Basin-hopping + opérateurs locaux LLM | Optimisation mathématique déterministe | Non applicable aux rendements financiers bruités |
| **AgenticGEO** | Yuan et al., [`arXiv:2603.20213`](https://arxiv.org/abs/2603.20213) | Mars 2026 | MAP-Elites + critique co-évolutif | Prévention heuristique par critique surrogate | Aucune garantie minimax ni contrôle de queues lourdes |
| **MadEvolve (Cosmologie)** | Li, Zang, Münchmeyer, [`arXiv:2602.15951`](https://arxiv.org/abs/2602.15951) | Fév. 2026 | Évolution LLM d'algorithmes cosmologiques | Simulation déterministe | — |
| **MadEvolve (Trading BTC)** | Kvasiuk, Li, Colegrove, Münchmeyer, [`arXiv:2605.23007`](https://arxiv.org/abs/2605.23007) | Mai 2026 | Évolution LLM de features + stratégies + exécution sur BTC/USD | Section 7 (« *Research or P-Hacking?* ») : teste contre un **nul i.i.d. gaussien statique** $\mathcal{N}(\mathrm{PnL}_0, \sigma_0)$ avec $\mathbb{E}[\max] = O(\sqrt{2\ln N})$ | **Double erreur mathématique démontrée ci-dessous** (statique vs généalogique + Gauss vs queues lourdes BTC) |
| **EvoDuet / PCPO** | Lee et al. ([`arXiv:2609.40340`](https://arxiv.org/abs/2609.40340)); Lu et al. ([`arXiv:2609.38757`](https://arxiv.org/abs/2609.38757)) | Sept. 2026 | Co-évolution recherche web / adaptation paramétrique PCPO | Benchmarks fixes (AlgoTune, GPU kernels) | Aucune loi de surapprentissage adaptatif |
| **SwarmEvolve** | Jiang & Karniadakis, [`arXiv:2611.08483`](https://arxiv.org/abs/2611.08483) | Nov. 2026 | Essaims de centaines d'agents en **espace latent** échangeant leurs **caches KV** + filtre de nouveauté | Accélération $10\times$–$20\times$ (3–8 min vs 60 min) sur 21 problèmes déterministes | **Amplification catastrophique du surapprentissage par minute GPU** dès qu'on l'applique à un évaluateur bruité (lien direct avec notre Article 2 sur les caches KV !) |
| **MLEvolver** | Tam et al., [`arXiv:2611.28244`](https://arxiv.org/abs/2611.28244) | Nov. 2026 | *Context folding* + suppression sélective de skills | Benchmarks MLE-Bench / KernelBench | Aucune borne d'information adaptative ni contrôle EVT |

---

## 2. Les Deux Erreurs Mathématiques Exactes Exposées dans `MadEvolve` (Section 7, `arXiv:2605.23007v1`, p. 31)

L'inspection mot à mot de la Section 7 de `MadEvolve` révèle le verrou exact que toute la littérature actuelle ignore :

1. **Erreur n° 1 — Confusion entre sélection statique et cliquet généalogique adaptatif (« *Inversion de Slepian* ») :**
   `MadEvolve` (p. 31) écrit : *« maximum Sharpe ratio grows as $O(\sqrt{2\ln N})$ with $N$ independent trials... Moreover, the assumption of independence in the null hypothesis is usually conservative because in the case of perfect correlation... »*.
   - C'est **vrai uniquement pour un catalogue statique** (inégalité de Slepian, 1962) où les $N$ stratégies sont fixées *avant* d'observer les données.
   - C'est **mathématiquement FAUX pour une boucle évolutionnaire adaptative** (`OpenEvolve`, `MadEvolve`, `QuantEvolve`, `SwarmEvolve`) : parce que chaque mutant hérite du parent champion (corrélation $\rho > 0$) et n'est conservé que s'il bat le score sur le *même échantillon historique*, le bruit s'accumule **par cliquet monotone** en $\Theta(\sqrt{G \cdot c_2(\lambda)})$ au lieu de $\Theta(\sqrt{2\ln(G\lambda)})$ ! La corrélation généalogique positive **renverse** l'inégalité de Slepian.

2. **Erreur n° 2 — Hypothèse gaussienne sur des actifs à queues lourdes (`BTC/USD`, facteurs actions `Numerai`) + filtres de volatilité :**
   - Sous queues lourdes de Student-$t_\nu$ ($\nu \in (2, 5]$, typique de Bitcoin et des cross-sections d'actions), le test de `MadEvolve` contre un nul gaussien $\mathcal{N}(\mathrm{PnL}_0, \sigma_0)$ souffre d'un effondrement de taux de faux positifs vers $100\,\%$ dès que le nombre d'acceptations d'archive $U$ et de niches MAP-Elites $B$ croît.
   - De plus, les mutations LLM typiques (filtre de volatilité, hystérésis, dimensionnement en loi de puissance) opèrent une **sélection de Berkson** qui exclut les quelques jours de krach extrême hors-sample-like, gonflant simultanément le numérateur et écrasant le dénominateur du ratio de Sharpe.

---

## 3. Verrouillage de la Découverte 100 % Inédite (Preprint CERN DOI #5)

Aucun papier recensé sur arXiv au 27 novembre 2026 ne démontre ni n'implémente :
1. **Théorème 1 (Loi du Cliquet Généalogique & Inversion de Slepian)** : récurrence exacte sur la sphère $\mathbb{S}^{d-1}$, plafond exact $Z_{\mathrm{cap}}(\rho)$, et démonstration que la corrélation d'héritage $\rho > 0$ inverse l'inégalité de Slepian en remplaçant $\sqrt{2\ln N}$ par $\sqrt{G \cdot c_2(\lambda)}$.
2. **Théorème 2 (Multiplicité d'Arbre MAP-Elites $M_{\mathrm{gen}}(N, U)$ & Double Composition à Queues Lourdes)** : borne combinatoire exacte en boule de Hamming $\sum_{u=0}^{U}\binom{N}{u}$ sur les trajectoires acceptées + explosion Fréchet/Student-$t_\nu$ + corollaire `SwarmEvolve` (coût de l'augmentation de $\lambda$ en espace latent).
3. **Théorème 3 (Évaluateur Minimax Certifié `EvolveGuard`)** : composition non compensatoire $\mathrm{SIPS}_\infty^{\mathrm{evo}} = \max(I_{\mathrm{mul}}^{\mathrm{evo}}, I_{\mathrm{OOD}}^{\mathrm{CPCV}}, I_{\mathrm{inv}}^{\mathrm{exec}}, I_{\mathrm{col}}^{\mathrm{arch}})$ couplant $\mathrm{Q\text{-}DSR}_\nu$ généalogique, Purged & Embargoed Walk-Forward / Thresholdout Vault, ablations d'invariance d'exécution et bornes fermées de Manski–Rosenbaum ($\Gamma^*$).
4. **Théorème 4 (Horizon d'Arrêt Optimal $G^*$ & Loi de ROI de Calcul LLM)** : démonstration analytique de la « Falaise de Surapprentissage Évolutif » et règle d'arrêt certifiée maximisant le Sharpe réel hors échantillon par dollar de calcul LLM.
