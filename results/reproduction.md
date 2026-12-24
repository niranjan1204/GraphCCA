# Reproduction of the published baselines

Each cell is our mean ± standard deviation over the runs, then (published, difference).
Of 65 published numbers (first metric of each table), 30 are matched within 2 points, ours is higher on 13 and lower on 22.

## Lower than published

| task | dataset | method | difference | 1000 steps or k-means | source |
|---|---|---|---|---|---|
| Link prediction | cora | deepwalk | -2.1 |  | Kipf and Welling 2016 |
| Link prediction | cora | vgae | -3.0 | -0.4 | Kipf and Welling 2016 |
| Link prediction | cora | arvga | -11.6 | -0.5 | Pan et al. 2018 |
| Link prediction | citeseer | deepwalk | -14.3 |  | Kipf and Welling 2016 |
| Link prediction | citeseer | vgae | -5.4 | -1.9 | Kipf and Welling 2016 |
| Link prediction | citeseer | arvga | -13.2 | -2.8 | Pan et al. 2018 |
| Link prediction | pubmed | deepwalk | -11.1 |  | Kipf and Welling 2016 |
| Link prediction | pubmed | vgae | -5.3 | +1.9 | Kipf and Welling 2016 |
| Node classification, DGI's classifier | cora | gae | -8.3 |  | GATE, Salehi and Davulcu 2019 |
| Node classification, DGI's classifier | cora | vgae | -12.8 | +0.3 | GATE, Salehi and Davulcu 2019 |
| Node classification, DGI's classifier | citeseer | gae | -4.7 |  | GATE, Salehi and Davulcu 2019 |
| Node classification, DGI's classifier | citeseer | vgae | -4.6 | +2.0 | GATE, Salehi and Davulcu 2019 |
| Node classification, DGI's classifier | pubmed | vgae | -6.1 | +4.8 | GATE, Salehi and Davulcu 2019 |
| Node clustering | cora | vgae | -12.2 | -1.9 | Pan et al. 2018 |
| Node clustering | cora | arvga | -22.6 | +1.1 | Pan et al. 2018 |
| Node clustering | cora | gala | -19.6 | -13.7 | Park et al. 2019 |
| Node clustering | citeseer | arvga | -24.1 | -1.3 | Pan et al. 2018 |
| Node clustering | citeseer | gala | -25.1 | -16.8 | Park et al. 2019 |
| Node clustering | pubmed | vgae | -4.3 | -1.9 | Pan et al. 2018 |
| Node clustering | pubmed | arga | -5.6 |  | Pan et al. 2018 |
| Node clustering | pubmed | gala | -12.1 | -2.9 | Park et al. 2019 |
| Graph2Gauss link | pubmed | graph2gauss | -2.3 |  | Bojchevski and Guennemann 2018 |

## Higher than published

| task | dataset | method | difference | 1000 steps or k-means | source |
|---|---|---|---|---|---|
| Link prediction | citeseer | gae | +2.0 |  | Kipf and Welling 2016 |
| Node classification, DGI's classifier | cora | deepwalk+features | +2.1 |  | Velickovic et al. 2019 |
| Node classification, DGI's classifier | citeseer | deepwalk | +3.4 |  | Velickovic et al. 2019 |
| Node classification, DGI's classifier | citeseer | deepwalk+features | +7.6 |  | Velickovic et al. 2019 |
| Node classification, DGI's classifier | pubmed | deepwalk | +5.3 |  | Velickovic et al. 2019 |
| Node clustering | cora | deepwalk | +14.9 |  | Pan et al. 2018 |
| Node clustering | cora | gae | +2.7 |  | Pan et al. 2018 |
| Node clustering | cora | tadw | +6.1 |  | Pan et al. 2018 |
| Node clustering | citeseer | deepwalk | +10.6 |  | Pan et al. 2018 |
| Node clustering | citeseer | gae | +17.1 |  | Pan et al. 2018 |
| Node clustering | citeseer | vgae | +9.1 | +16.4 | Pan et al. 2018 |
| Node clustering | citeseer | features | +9.1 |  | Pan et al. 2018 |
| Node clustering | citeseer | tadw | +21.5 |  | Pan et al. 2018 |

## Where this departs from the papers

| method | departure |
|---|---|
| VGAE, ARVGA | Also run with 1000 training steps (`-1000`). At the papers' 200 they are still improving. |
| ARGA, ARVGA | Five reconstruction steps to each discriminator step. The authors' code could not be read, so this and the discriminator's widths are from memory of it. |
| GAE family | Above 5000 nodes (Pubmed) a random sample of unlinked pairs stands in for all of them. |
| GALA | Layer widths 256 and 128 are our choice; the paper's supplement was not available. The link loss is weighted 10000 (chosen on Citeseer's validation links) and trained 500 steps; clustering trains 2000, once each on Citeseer and Pubmed. Clustering with k-means is shown too (`gala-kmeans`). |
| Graph2Gauss | Runs on its authors' copies of Citeseer and Pubmed, made undirected, and scores a pair by the divergence averaged over both directions. 3 hops on Citeseer and 2 on Pubmed. |
| TADW | No published number for this link task; its clustering numbers are compared. |

## Gaps that were traced

- **DeepWalk link prediction on Citeseer and Pubmed.** A 10% test split leaves many papers with no
  training link (32% of held-out Citeseer links and 24% of Pubmed links touch one in the first
  split). DeepWalk has nothing for them. Between papers that keep a link, AUC is 89.9 and 92.2, above
  the published 80.5 and 84.4. How the VGAE authors scored such papers is not stated.
- **Graph2Gauss link prediction.** With a plain random split it is 4 to 5 points short. Its authors'
  split leaves every paper at least one training link; with that split Citeseer matches and Pubmed
  is about 2 points short.
- **K-means on words.** Comes near the published number only once word counts are weighted by rarity
  (tf-idf); on raw counts it is far lower on Cora and Citeseer. Weighted, Citeseer is 9 points above.

## Gaps that are not explained

- **GAE classification with DGI's classifier** (Cora, Citeseer). The table these numbers come from
  does not state the GAE settings.
- **GALA clustering.** Its layer widths are not known. Other word weightings on Citeseer did not
  close the gap.
- **ARGA clustering on Pubmed**, **ARVGA link prediction on Citeseer** (just short at 1000 steps)
  and **Graph2Gauss link prediction on Pubmed**.
- **Clustering on Citeseer** is far above the published GAE, VGAE, DeepWalk and TADW numbers.

## Link prediction

### cora

| method | runs | AUC | AP |
|---|---|---|---|
| deepwalk | 10 | 81.0 ± 0.9 (83.1, -2.1) | 86.9 ± 0.6 (85.0, +1.9) |
| gae* | 10 | 85.5 ± 1.1 (84.3, +1.2) | 89.0 ± 0.7 (88.1, +0.9) |
| vgae* | 10 | 85.5 ± 0.8 (84.0, +1.5) | 88.8 ± 0.6 (87.7, +1.1) |
| vgae*-1000 | 5 | 86.1 ± 0.7 (84.0, +2.1) | 89.1 ± 0.7 (87.7, +1.4) |
| gae | 10 | 91.8 ± 0.7 (91.0, +0.8) | 92.0 ± 0.9 (92.0, +0.0) |
| vgae | 10 | 88.4 ± 1.4 (91.4, -3.0) | 88.6 ± 1.7 (92.6, -4.0) |
| vgae-1000 | 5 | 91.0 ± 0.7 (91.4, -0.4) | 92.0 ± 0.5 (92.6, -0.6) |
| arga | 10 | 91.8 ± 1.0 (92.4, -0.6) | 92.0 ± 1.0 (93.2, -1.2) |
| arvga | 10 | 80.8 ± 3.4 (92.4, -11.6) | 81.0 ± 3.9 (92.6, -11.6) |
| arvga-1000 | 5 | 91.9 ± 0.6 (92.4, -0.5) | 92.8 ± 0.8 (92.6, +0.2) |
| gala | 5 | 94.5 ± 1.0 | 94.6 ± 1.0 |
| deepwalk+features | 10 | 84.9 ± 0.9 | 89.4 ± 0.4 |
| tadw | 10 | 88.9 ± 0.7 | 90.5 ± 0.7 |
| autoencoder | 10 | 85.5 ± 1.1 | 87.1 ± 1.0 |
| autoencoder+links | 10 | 93.0 ± 0.8 | 93.7 ± 0.7 |
| cca | 10 | 91.7 ± 0.8 | 93.0 ± 0.6 |
| concat | 10 | 88.4 ± 0.8 | 91.1 ± 0.5 |
| deepwalk+links | 10 | 83.0 ± 1.2 | 88.4 ± 0.8 |
| node2vec | 10 | 81.3 ± 0.7 | 87.0 ± 0.4 |

### citeseer

| method | runs | AUC | AP |
|---|---|---|---|
| deepwalk | 10 | 66.2 ± 1.9 (80.5, -14.3) | 76.4 ± 1.6 (83.6, -7.2) |
| gae* | 10 | 78.2 ± 1.1 (78.7, -0.5) | 83.8 ± 0.7 (84.1, -0.3) |
| vgae* | 10 | 77.6 ± 1.7 (78.9, -1.3) | 83.2 ± 1.2 (84.1, -0.9) |
| vgae*-1000 | 5 | 79.5 ± 1.9 (78.9, +0.6) | 84.2 ± 1.5 (84.1, +0.1) |
| gae | 10 | 91.5 ± 0.6 (89.5, +2.0) | 91.8 ± 0.8 (89.9, +1.9) |
| vgae | 10 | 85.4 ± 2.2 (90.8, -5.4) | 86.0 ± 2.0 (92.0, -6.0) |
| vgae-1000 | 5 | 88.9 ± 0.4 (90.8, -1.9) | 90.3 ± 0.5 (92.0, -1.7) |
| arga | 10 | 91.6 ± 0.8 (91.9, -0.3) | 91.6 ± 0.8 (93.0, -1.4) |
| arvga | 10 | 79.2 ± 1.8 (92.4, -13.2) | 80.1 ± 2.0 (93.0, -12.9) |
| arvga-1000 | 5 | 89.6 ± 0.9 (92.4, -2.8) | 90.9 ± 0.8 (93.0, -2.1) |
| gala | 5 | 94.4 ± 0.8 (94.4, -0.0) | 95.1 ± 0.6 (94.8, +0.3) |
| deepwalk+features | 10 | 72.8 ± 1.6 | 81.3 ± 1.2 |
| tadw | 10 | 94.4 ± 0.8 | 95.3 ± 0.7 |
| autoencoder | 10 | 93.0 ± 1.0 | 93.6 ± 0.8 |
| autoencoder+links | 10 | 95.6 ± 0.8 | 96.4 ± 0.6 |
| cca | 10 | 94.8 ± 0.8 | 95.4 ± 0.8 |
| concat | 10 | 84.5 ± 0.9 | 88.2 ± 0.9 |
| deepwalk+links | 10 | 72.6 ± 1.4 | 82.1 ± 1.1 |
| node2vec | 10 | 66.3 ± 1.9 | 76.7 ± 1.8 |

### pubmed

| method | runs | AUC | AP |
|---|---|---|---|
| deepwalk | 5 | 73.3 ± 0.5 (84.4, -11.1) | 82.2 ± 0.4 (84.1, -1.9) |
| gae* | 5 | 83.6 ± 0.5 (82.2, +1.4) | 87.2 ± 0.4 (87.4, -0.2) |
| vgae* | 5 | 82.8 ± 0.6 (82.7, +0.1) | 87.6 ± 0.5 (87.5, +0.1) |
| vgae*-1000 | 5 | 83.9 ± 0.4 (82.7, +1.2) | 88.8 ± 0.4 (87.5, +1.3) |
| gae | 5 | 95.3 ± 0.3 (96.4, -1.1) | 95.4 ± 0.3 (96.5, -1.1) |
| vgae | 5 | 89.1 ± 2.7 (94.4, -5.3) | 89.9 ± 2.5 (94.7, -4.8) |
| vgae-1000 | 5 | 96.3 ± 0.2 (94.4, +1.9) | 96.5 ± 0.3 (94.7, +1.8) |
| arga | 3 | 97.0 ± 0.2 (96.8, +0.2) | 97.4 ± 0.2 (97.1, +0.3) |
| arvga | 3 | 97.0 ± 0.1 (96.5, +0.5) | 97.4 ± 0.2 (96.8, +0.6) |
| arvga-1000 | 3 | 96.8 ± 0.2 (96.5, +0.3) | 97.0 ± 0.2 (96.8, +0.2) |
| gala | 3 | 91.2 ± 0.1 | 91.1 ± 0.2 |
| deepwalk+features | 5 | 81.9 ± 0.4 | 87.1 ± 0.3 |
| tadw | 5 | 91.9 ± 0.3 | 92.0 ± 0.3 |
| autoencoder | 5 | 91.1 ± 0.2 | 91.3 ± 0.3 |
| autoencoder+links | 5 | 95.9 ± 0.1 | 95.5 ± 0.2 |
| cca | 5 | 94.0 ± 0.3 | 94.4 ± 0.2 |
| concat | 5 | 88.0 ± 0.4 | 90.2 ± 0.4 |
| deepwalk+links | 5 | 73.8 ± 0.6 | 82.8 ± 0.4 |
| node2vec | 5 | 73.3 ± 0.6 | 82.2 ± 0.5 |

## Node classification, DGI's classifier

### cora

| method | runs | accuracy |
|---|---|---|
| deepwalk | 10 | 69.0 ± 1.1 (67.2, +1.8) |
| gae | 10 | 73.5 ± 1.7 (81.8, -8.3) |
| vgae | 10 | 59.6 ± 8.6 (72.4, -12.8) |
| vgae-1000 | 5 | 72.7 ± 1.9 (72.4, +0.3) |
| arga | 10 | 74.8 ± 1.4 |
| arvga | 10 | 48.5 ± 7.9 |
| arvga-1000 | 5 | 75.4 ± 1.9 |
| gala | 3 | 72.5 ± 1.0 |
| features | 10 | 47.8 ± 0.4 (47.9, -0.1) |
| deepwalk+features | 10 | 72.8 ± 0.9 (70.7, +2.1) |
| dgi | 10 | 81.3 ± 0.8 (82.3, -1.0) |
| tadw | 10 | 66.5 ± 1.6 |
| autoencoder | 10 | 57.7 ± 2.2 |
| autoencoder+links | 10 | 64.1 ± 2.2 |
| cca | 10 | 48.3 ± 2.0 |
| concat | 10 | 77.1 ± 1.1 |
| deepwalk+links | 10 | 67.3 ± 1.7 |
| node2vec | 10 | 69.0 ± 1.6 |

### citeseer

| method | runs | accuracy |
|---|---|---|
| deepwalk | 10 | 46.6 ± 2.3 (43.2, +3.4) |
| gae | 10 | 64.5 ± 1.7 (69.2, -4.7) |
| vgae | 10 | 51.1 ± 6.7 (55.7, -4.6) |
| vgae-1000 | 5 | 57.7 ± 2.6 (55.7, +2.0) |
| arga | 10 | 63.7 ± 2.7 |
| arvga | 10 | 35.2 ± 4.2 |
| arvga-1000 | 5 | 63.7 ± 2.2 |
| gala | 1 | 58.4 ± 0.0 |
| features | 10 | 49.4 ± 0.2 (49.3, +0.1) |
| deepwalk+features | 10 | 59.0 ± 1.2 (51.4, +7.6) |
| dgi | 10 | 69.9 ± 1.3 (71.8, -1.9) |
| tadw | 10 | 57.1 ± 1.8 |
| autoencoder | 10 | 52.1 ± 2.3 |
| autoencoder+links | 10 | 47.7 ± 3.0 |
| cca | 10 | 38.3 ± 2.6 |
| concat | 10 | 61.4 ± 2.1 |
| deepwalk+links | 10 | 46.6 ± 1.5 |
| node2vec | 10 | 48.4 ± 1.9 |

### pubmed

| method | runs | accuracy |
|---|---|---|
| deepwalk | 5 | 70.6 ± 1.3 (65.3, +5.3) |
| gae | 5 | 76.9 ± 2.4 (78.2, -1.3) |
| vgae | 5 | 65.5 ± 1.5 (71.6, -6.1) |
| vgae-1000 | 5 | 76.4 ± 1.9 (71.6, +4.8) |
| arga | 3 | 74.7 ± 3.7 |
| arvga | 3 | 72.5 ± 2.7 |
| arvga-1000 | 3 | 76.7 ± 2.9 |
| gala | 1 | 76.4 ± 0.0 |
| features | 5 | 69.3 ± 0.3 (69.1, +0.2) |
| deepwalk+features | 5 | 75.9 ± 0.7 (74.3, +1.6) |
| dgi | 5 | 76.6 ± 0.8 (76.8, -0.2) |
| tadw | 5 | 72.3 ± 0.5 |
| autoencoder | 5 | 67.1 ± 2.4 |
| autoencoder+links | 5 | 74.6 ± 2.1 |
| cca | 5 | 54.3 ± 2.5 |
| concat | 5 | 78.0 ± 0.7 |
| deepwalk+links | 5 | 69.7 ± 1.0 |
| node2vec | 5 | 70.4 ± 1.8 |

## Node classification, logistic regression tuned on validation (ours)

### cora

| method | runs | accuracy |
|---|---|---|
| deepwalk | 10 | 70.8 ± 1.1 |
| gae | 10 | 74.1 ± 1.6 |
| vgae | 10 | 66.6 ± 4.8 |
| vgae-1000 | 5 | 74.0 ± 2.1 |
| arga | 10 | 75.6 ± 1.1 |
| arvga | 10 | 61.1 ± 2.7 |
| arvga-1000 | 5 | 76.3 ± 1.0 |
| gala | 3 | 76.3 ± 1.2 |
| features | 10 | 60.4 ± 0.0 |
| deepwalk+features | 10 | 76.1 ± 0.7 |
| dgi | 10 | 81.7 ± 0.4 |
| tadw | 10 | 69.4 ± 0.9 |
| autoencoder | 10 | 68.8 ± 0.5 |
| autoencoder+links | 10 | 75.3 ± 0.8 |
| cca | 10 | 77.5 ± 1.0 |
| concat | 10 | 79.1 ± 0.7 |
| deepwalk+links | 10 | 71.4 ± 1.5 |
| node2vec | 10 | 72.2 ± 1.0 |

### citeseer

| method | runs | accuracy |
|---|---|---|
| deepwalk | 10 | 52.3 ± 1.1 |
| gae | 10 | 66.1 ± 2.1 |
| vgae | 10 | 57.1 ± 3.6 |
| vgae-1000 | 5 | 61.9 ± 2.6 |
| arga | 10 | 66.0 ± 2.1 |
| arvga | 10 | 42.4 ± 4.2 |
| arvga-1000 | 5 | 65.8 ± 0.9 |
| gala | 1 | 66.6 ± 0.0 |
| features | 10 | 62.7 ± 0.0 |
| deepwalk+features | 10 | 62.2 ± 1.1 |
| dgi | 10 | 71.8 ± 1.0 |
| tadw | 10 | 63.6 ± 0.9 |
| autoencoder | 10 | 66.3 ± 0.8 |
| autoencoder+links | 10 | 61.8 ± 1.7 |
| cca | 10 | 62.5 ± 1.0 |
| concat | 10 | 68.1 ± 1.2 |
| deepwalk+links | 10 | 50.9 ± 1.1 |
| node2vec | 10 | 51.9 ± 1.2 |

### pubmed

| method | runs | accuracy |
|---|---|---|
| deepwalk | 5 | 74.3 ± 0.7 |
| gae | 5 | 77.5 ± 2.4 |
| vgae | 5 | 68.8 ± 3.3 |
| vgae-1000 | 5 | 77.3 ± 1.2 |
| arga | 3 | 79.6 ± 1.3 |
| arvga | 3 | 78.4 ± 2.7 |
| arvga-1000 | 3 | 79.6 ± 1.4 |
| gala | 1 | 75.9 ± 0.0 |
| features | 5 | 73.9 ± 0.0 |
| deepwalk+features | 5 | 78.9 ± 0.9 |
| dgi | 5 | 79.5 ± 0.5 |
| tadw | 5 | 74.1 ± 0.6 |
| autoencoder | 5 | 73.4 ± 0.5 |
| autoencoder+links | 5 | 80.1 ± 0.6 |
| cca | 5 | 75.8 ± 0.6 |
| concat | 5 | 79.2 ± 0.5 |
| deepwalk+links | 5 | 73.9 ± 1.0 |
| node2vec | 5 | 74.2 ± 1.7 |

## Node clustering

### cora

| method | runs | ACC | NMI | ARI |
|---|---|---|---|---|
| deepwalk | 10 | 63.3 ± 1.0 (48.4, +14.9) | 44.9 ± 0.6 (32.7, +12.2) | 37.5 ± 0.8 (24.3, +13.2) |
| gae | 10 | 62.3 ± 3.3 (59.6, +2.7) | 46.6 ± 1.2 (42.9, +3.7) | 39.2 ± 2.6 (34.7, +4.5) |
| vgae | 10 | 48.7 ± 5.9 (60.9, -12.2) | 37.0 ± 4.5 (43.6, -6.6) | 26.8 ± 4.9 (34.6, -7.8) |
| vgae-1000 | 5 | 59.0 ± 2.5 (60.9, -1.9) | 44.8 ± 0.8 (43.6, +1.2) | 35.4 ± 2.7 (34.6, +0.8) |
| arga | 10 | 63.6 ± 2.7 (64.0, -0.4) | 47.6 ± 1.6 (44.9, +2.7) | 40.6 ± 2.3 (35.2, +5.4) |
| arvga | 10 | 41.2 ± 7.5 (63.8, -22.6) | 28.3 ± 6.8 (45.0, -16.7) | 19.3 ± 5.7 (37.4, -18.1) |
| arvga-1000 | 5 | 64.9 ± 2.7 (63.8, +1.1) | 47.7 ± 1.2 (45.0, +2.7) | 39.8 ± 3.3 (37.4, +2.4) |
| gala | 3 | 55.0 ± 2.5 (74.6, -19.6) | 40.9 ± 1.8 (57.7, -16.8) | 26.5 ± 4.4 (53.2, -26.7) |
| gala-kmeans | 3 | 60.9 ± 6.5 (74.6, -13.7) | 43.7 ± 5.0 (57.7, -14.0) | 36.4 ± 6.1 (53.2, -16.8) |
| features | 10 | 50.3 ± 3.0 (49.2, +1.1) | 32.6 ± 1.5 (32.1, +0.5) | 21.6 ± 2.4 (23.0, -1.4) |
| deepwalk+features | 10 | 66.1 ± 2.2 | 48.4 ± 0.9 | 40.4 ± 1.7 |
| dgi | 10 | 72.3 ± 1.2 | 54.3 ± 0.8 | 50.6 ± 1.9 |
| tadw | 10 | 62.1 ± 4.4 (56.0, +6.1) | 44.6 ± 2.0 (44.1, +0.5) | 36.3 ± 4.9 (33.2, +3.1) |
| autoencoder | 10 | 54.3 ± 0.8 | 34.9 ± 0.5 | 24.3 ± 1.0 |
| autoencoder+links | 10 | 68.8 ± 2.0 | 49.7 ± 1.2 | 46.1 ± 2.9 |
| cca | 10 | 66.6 ± 4.4 | 53.3 ± 2.1 | 44.7 ± 4.9 |
| concat | 10 | 70.2 ± 1.4 | 54.6 ± 0.9 | 46.7 ± 1.3 |
| deepwalk+links | 10 | 63.3 ± 1.2 | 45.0 ± 0.4 | 37.3 ± 0.7 |
| node2vec | 10 | 63.9 ± 1.6 | 46.4 ± 0.9 | 39.0 ± 1.2 |

### citeseer

| method | runs | ACC | NMI | ARI |
|---|---|---|---|---|
| deepwalk | 10 | 44.3 ± 0.9 (33.7, +10.6) | 23.0 ± 1.0 (8.8, +14.2) | 15.7 ± 1.4 (9.2, +6.5) |
| gae | 10 | 57.9 ± 3.7 (40.8, +17.1) | 33.8 ± 3.2 (17.6, +16.2) | 31.4 ± 4.3 (12.4, +19.0) |
| vgae | 10 | 43.5 ± 5.1 (34.4, +9.1) | 21.6 ± 3.8 (15.6, +6.0) | 18.2 ± 4.2 (9.3, +8.9) |
| vgae-1000 | 5 | 50.8 ± 2.1 (34.4, +16.4) | 28.0 ± 2.6 (15.6, +12.4) | 20.9 ± 3.3 (9.3, +11.6) |
| arga | 10 | 59.0 ± 5.3 (57.3, +1.7) | 34.1 ± 3.4 (35.0, -0.9) | 33.2 ± 4.7 (34.1, -0.9) |
| arvga | 10 | 30.3 ± 2.3 (54.4, -24.1) | 13.8 ± 3.8 (26.1, -12.3) | 9.0 ± 2.7 (24.5, -15.5) |
| arvga-1000 | 5 | 53.1 ± 3.6 (54.4, -1.3) | 31.3 ± 1.6 (26.1, +5.2) | 25.1 ± 2.9 (24.5, +0.6) |
| gala | 1 | 44.2 ± 0.0 (69.3, -25.1) | 27.2 ± 0.0 (44.1, -16.9) | 10.3 ± 0.0 (44.6, -34.3) |
| gala-kmeans | 1 | 52.5 ± 0.0 (69.3, -16.8) | 29.0 ± 0.0 (44.1, -15.1) | 22.6 ± 0.0 (44.6, -22.0) |
| features | 10 | 63.1 ± 1.4 (54.0, +9.1) | 37.1 ± 1.1 (30.5, +6.6) | 36.3 ± 1.9 (27.9, +8.4) |
| deepwalk+features | 10 | 43.7 ± 2.2 | 24.7 ± 1.9 | 14.7 ± 1.7 |
| dgi | 10 | 67.9 ± 0.5 | 42.0 ± 0.7 | 42.4 ± 0.8 |
| tadw | 10 | 67.0 ± 0.8 (45.5, +21.5) | 40.8 ± 0.7 (29.1, +11.7) | 41.3 ± 0.9 (22.8, +18.5) |
| autoencoder | 10 | 65.3 ± 1.0 | 39.4 ± 1.0 | 39.1 ± 1.3 |
| autoencoder+links | 10 | 56.2 ± 2.0 | 33.6 ± 1.7 | 28.8 ± 2.3 |
| cca | 10 | 57.4 ± 3.6 | 34.5 ± 2.6 | 28.0 ± 4.1 |
| concat | 10 | 56.3 ± 1.2 | 35.7 ± 0.8 | 27.0 ± 1.7 |
| deepwalk+links | 10 | 44.7 ± 1.0 | 22.5 ± 0.7 | 16.0 ± 0.6 |
| node2vec | 10 | 45.8 ± 1.6 | 23.6 ± 1.2 | 17.1 ± 1.8 |

### pubmed

| method | runs | ACC | NMI | ARI |
|---|---|---|---|---|
| deepwalk | 5 | 68.2 ± 0.2 | 29.9 ± 0.2 | 32.1 ± 0.2 |
| gae | 5 | 67.6 ± 1.8 (68.6, -1.0) | 27.6 ± 2.8 (29.6, -2.0) | 28.2 ± 3.7 (30.5, -2.3) |
| vgae | 5 | 64.6 ± 1.6 (68.9, -4.3) | 23.3 ± 1.8 (31.1, -7.8) | 23.0 ± 2.2 (30.2, -7.2) |
| vgae-1000 | 5 | 67.0 ± 2.6 (68.9, -1.9) | 27.9 ± 4.5 (31.1, -3.2) | 27.7 ± 4.7 (30.2, -2.5) |
| arga | 3 | 62.5 ± 4.6 (68.1, -5.6) | 26.8 ± 3.8 (27.6, -0.8) | 22.0 ± 6.6 (29.1, -7.1) |
| arvga | 3 | 64.7 ± 5.3 | 28.1 ± 4.2 | 25.5 ± 6.7 |
| arvga-1000 | 3 | 68.7 ± 2.0 | 32.5 ± 1.6 | 31.0 ± 2.5 |
| gala | 1 | 57.3 ± 0.0 (69.4, -12.1) | 17.9 ± 0.0 (32.7, -14.8) | 10.8 ± 0.0 (32.1, -21.3) |
| gala-kmeans | 1 | 66.5 ± 0.0 (69.4, -2.9) | 32.5 ± 0.0 (32.7, -0.2) | 29.2 ± 0.0 (32.1, -2.9) |
| features | 5 | 59.0 ± 0.0 (59.5, -0.5) | 29.9 ± 0.0 (31.5, -1.6) | 26.4 ± 0.0 (28.2, -1.8) |
| deepwalk+features | 5 | 71.1 ± 0.1 | 33.4 ± 0.2 | 34.3 ± 0.1 |
| dgi | 5 | 51.7 ± 1.1 | 17.1 ± 4.8 | 15.6 ± 5.2 |
| tadw | 5 | 60.8 ± 0.3 | 28.9 ± 0.3 | 25.2 ± 0.2 |
| autoencoder | 5 | 49.1 ± 8.8 | 17.1 ± 11.9 | 11.4 ± 13.5 |
| autoencoder+links | 5 | 68.4 ± 0.5 | 28.8 ± 0.8 | 29.6 ± 0.8 |
| cca | 5 | 68.2 ± 4.9 | 29.1 ± 8.5 | 29.0 ± 8.3 |
| concat | 5 | 70.0 ± 0.3 | 34.2 ± 0.4 | 32.9 ± 0.5 |
| deepwalk+links | 5 | 68.2 ± 0.2 | 29.7 ± 0.5 | 31.9 ± 0.6 |
| node2vec | 5 | 69.2 ± 0.1 | 29.2 ± 0.2 | 31.7 ± 0.3 |

## Graph2Gauss on its authors' data

| task | dataset | runs | AUC | AP |
|---|---|---|---|---|
| inductive | citeseer | 10 | 88.0 ± 1.1 (88.6, -0.6) | 87.5 ± 1.2 (88.3, -0.8) |
| inductive | pubmed | 5 | 92.0 ± 0.3 (92.2, -0.2) | 90.3 ± 0.4 (90.5, -0.2) |
| link | citeseer | 10 | 96.9 ± 0.3 (96.1, +0.8) | 96.5 ± 1.0 (96.2, +0.3) |
| link | pubmed | 5 | 95.1 ± 0.3 (97.4, -2.3) | 94.1 ± 0.4 (97.8, -3.8) |

