Link AUC on the test splits, Bayesian fit / ordinary CCA with the same weighting.

### cora

| Scoring | Method | random | two-hop |
|---|---|---|---|
| unsupervised | graphcca shared | 0.937 / 0.940 | 0.633 / 0.636 |
| unsupervised | graphcca shared + views | 0.939 / 0.942 | 0.677 / 0.677 |
| trained | graphcca shared | 0.937 / 0.940 | 0.676 / 0.682 |
| trained | graphcca shared + views | 0.940 / 0.941 | 0.736 / 0.735 |

### citeseer

| Scoring | Method | random | two-hop |
|---|---|---|---|
| unsupervised | graphcca shared | 0.936 / 0.944 | 0.610 / 0.610 |
| unsupervised | graphcca shared + views | 0.954 / 0.952 | 0.725 / 0.725 |
| trained | graphcca shared | 0.935 / 0.943 | 0.631 / 0.631 |
| trained | graphcca shared + views | 0.971 / 0.972 | 0.769 / 0.769 |

### pubmed

| Scoring | Method | random | two-hop |
|---|---|---|---|
| unsupervised | graphcca shared | 0.949 / 0.948 | 0.610 / 0.610 |
| unsupervised | graphcca shared + views | 0.952 / 0.951 | 0.636 / 0.635 |
| trained | graphcca shared | 0.949 / 0.948 | 0.612 / 0.612 |
| trained | graphcca shared + views | 0.961 / 0.961 | 0.693 / 0.693 |
