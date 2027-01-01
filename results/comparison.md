# GraphCCA against every baseline on the same splits

GraphCCA is `graphcca shared + views` (for new papers, `+ text`). The baseline shown is
the one furthest ahead of GraphCCA on test, which favours the baselines. Both means are
over the splits that baseline ran on. *Splits won* counts those where GraphCCA scores
above it. Means within 0.005 are level.

Of 24 settings GraphCCA is ahead in 2, level in 3 and behind in 19.

## cora (10 test splits)

| Setting | GraphCCA | Best baseline | | Splits won | GraphCCA's rank |
|---|---|---|---|---|---|
| Links, unsupervised, random | 0.946 | 0.943 gala | level | 4 of 5 | 1 of 21 |
| Links, unsupervised, two-hop | 0.677 | 0.754 autoencoder + links | behind | 0 of 10 | 4 of 21 |
| Links, trained, random | 0.944 | 0.950 dgi | behind | 0 of 10 | 2 of 20 |
| Links, trained, two-hop | 0.740 | 0.746 autoencoder + links | behind | 4 of 10 | 3 of 20 |
| New papers, random | 0.897 | 0.886 gala | ahead | 4 of 5 | 1 of 14 |
| New papers, two-hop | 0.640 | 0.652 autoencoder + links | behind | 1 of 10 | 6 of 14 |
| Classification (accuracy) | 0.799 | 0.818 dgi | behind | 1 of 10 | 2 of 20 |
| Clustering (NMI) | 0.569 | 0.554 classical cca | ahead | 8 of 10 | 1 of 20 |

## citeseer (10 test splits)

| Setting | GraphCCA | Best baseline | | Splits won | GraphCCA's rank |
|---|---|---|---|---|---|
| Links, unsupervised, random | 0.959 | 0.969 autoencoder + links | behind | 0 of 10 | 2 of 21 |
| Links, unsupervised, two-hop | 0.727 | 0.792 autoencoder + links | behind | 0 of 10 | 3 of 21 |
| Links, trained, random | 0.974 | 0.973 concat | level | 6 of 10 | 1 of 20 |
| Links, trained, two-hop | 0.771 | 0.792 autoencoder + links | behind | 1 of 10 | 3 of 20 |
| New papers, random | 0.949 | 0.956 autoencoder + links | behind | 1 of 10 | 2 of 14 |
| New papers, two-hop | 0.680 | 0.702 autoencoder + links | behind | 0 of 10 | 4 of 14 |
| Classification (accuracy) | 0.661 | 0.711 dgi | behind | 0 of 10 | 8 of 20 |
| Clustering (NMI) | 0.386 | 0.435 dgi | behind | 0 of 10 | 7 of 20 |

## pubmed (5 test splits)

| Setting | GraphCCA | Best baseline | | Splits won | GraphCCA's rank |
|---|---|---|---|---|---|
| Links, unsupervised, random | 0.952 | 0.965 vgae (links + words) | behind | 0 of 5 | 6 of 21 |
| Links, unsupervised, two-hop | 0.632 | 0.712 autoencoder + links | behind | 0 of 5 | 10 of 21 |
| Links, trained, random | 0.960 | 0.965 vgae (links + words) | level | 0 of 5 | 4 of 20 |
| Links, trained, two-hop | 0.694 | 0.712 autoencoder + links | behind | 0 of 5 | 2 of 20 |
| New papers, random | 0.939 | 0.946 autoencoder + links | behind | 0 of 5 | 2 of 14 |
| New papers, two-hop | 0.640 | 0.669 autoencoder + links | behind | 0 of 5 | 3 of 14 |
| Classification (accuracy) | 0.774 | 0.827 graph2gauss | behind | 0 of 5 | 9 of 20 |
| Clustering (NMI) | 0.262 | 0.344 graph2gauss | behind | 0 of 5 | 15 of 20 |
