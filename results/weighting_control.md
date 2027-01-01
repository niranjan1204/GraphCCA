Link AUC on the test splits, Bayesian fit / ordinary CCA with the same weighting.

### cora

| Scoring | Method | random | two-hop |
|---|---|---|---|
| unsupervised | graphcca shared | 0.941 / 0.942 | 0.637 / 0.644 |
| unsupervised | graphcca shared + views | 0.943 / 0.945 | 0.677 / 0.678 |
| trained | graphcca shared | 0.941 / 0.942 | 0.680 / 0.687 |
| trained | graphcca shared + views | 0.944 / 0.944 | 0.740 / 0.740 |

### citeseer

| Scoring | Method | random | two-hop |
|---|---|---|---|
| unsupervised | graphcca shared | 0.940 / 0.944 | 0.609 / 0.610 |
| unsupervised | graphcca shared + views | 0.959 / 0.958 | 0.727 / 0.727 |
| trained | graphcca shared | 0.939 / 0.944 | 0.633 / 0.626 |
| trained | graphcca shared + views | 0.974 / 0.974 | 0.771 / 0.770 |

### pubmed

| Scoring | Method | random | two-hop |
|---|---|---|---|
| unsupervised | graphcca shared | 0.949 / 0.947 | 0.606 / 0.605 |
| unsupervised | graphcca shared + views | 0.952 / 0.950 | 0.632 / 0.632 |
| trained | graphcca shared | 0.949 / 0.947 | 0.608 / 0.607 |
| trained | graphcca shared + views | 0.960 / 0.960 | 0.694 / 0.694 |
