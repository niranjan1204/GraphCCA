# GraphCCA: adding side information to graph node embeddings

## Question

A graph embedding such as DeepWalk sees only who links to whom. Citation networks also carry the
words of each paper. Does combining the two views with Bayesian canonical correlation analysis
(CCA) do better than either view alone, or than gluing them together?

In short: it beats joining the two views side by side (ahead in 16 of 24 settings, behind in 3), but
not the best of the published and citation-trained baselines (ahead in 2, behind in 19).

## Method

**GraphCCA** has two inputs for every paper:

1. a **link view**: 50-dimensional DeepWalk vectors learned from the training graph;
2. a **text view**: the tf-idf bag of words compressed by a denoising autoencoder.

Bayesian CCA finds a latent variable that explains both. The model comes with two assumptions
about noise:

- **graphcca shared** gives each view its own full noise covariance. Whatever is private to a view
  is noise, so the embedding holds only what text and links share, and each shared direction is
  weighted by how strongly the two views agree on it. **This is GraphCCA** in the headline results.
- **graphcca** gives each view a single noise level. Structure private to one view then takes up
  latent dimensions of its own, and all of them enter the embedding.

With **+ views**, each paper's two views are kept next to the embedding, weighted, so that what
only one view knows is not lost.

Four tasks test it:

- **Link prediction**: find held-out links between known papers.
- **New papers**: find the links of a paper from its text alone.
- **Node classification**: predict a paper's topic from its embedding.
- **Node clustering**: recover the topics by grouping the embeddings.

It is compared with three kinds of **baseline**, all tuned on validation data in the same way and
scored on the same splits, none of which played a part in the tuning:

- its own **building blocks**: the words, the text view, DeepWalk, the two views joined (concat)
  and classical CCA;
- **published methods** for attributed graphs: GAE, VGAE, ARGA, ARVGA, DGI, GALA, Graph2Gauss,
  TADW and node2vec;
- **citation-trained** versions of the building blocks: DeepWalk joined with the words, DeepWalk
  trained further on the links, and the autoencoder trained to predict links as well as to restore
  words.

Adamic-Adar, a count of shared neighbours, is an outside reference.

## Implementation

The code is in `src/graphcca/`.

| Module | Role |
|---|---|
| `data.py` | load Planetoid files and labels |
| `splits.py` | edge splits and negative pairs |
| `deepwalk.py`, `autoencoder.py` | the two views |
| `cca.py` | Bayesian and classical CCA |
| `embeddings.py`, `methods.py` | how views are combined, and what each method can be tuned over |
| `gae.py`, `link_prediction.py` | graph autoencoders, pair scorers |
| `link_task.py`, `new_node_task.py`, `node_task.py` | the link, new-paper and node tasks |
| `compared.py` | the published and citation-trained baselines on the same splits |
| `tuning.py`, `pipeline.py`, `cli.py`, `report.py` | choosing settings, test runs, tables |
| `baselines/`, `clustering.py` | node2vec, TADW, DGI, GALA, Graph2Gauss; node clustering |

The published baselines are run at their papers' settings by `scripts/reproduce.py`. How close
they come to the published numbers is in [results/reproduction.md](results/reproduction.md).

### Data and splits

Node features are rebuilt from the Planetoid `allx` and `tx` matrices in the order given by
`test.index`. Citeseer lists some nodes in no file, so they get all-zero features. The graph is
undirected and self-loops are removed. The pickles are read with an unpickler that accepts only the
array and container types they need.

Undirected edges are shuffled into 10% test, 5% validation and 85% training. Validation and test
get two kinds of non-edges of the same size: **random** pairs, and **two-hop** pairs that share a
neighbour. Two-hop negatives for training come from the training graph alone. Everything learned
from the graph sees the training edges only.

### DeepWalk

Each walk picks a uniformly random neighbour at every step; a walk from a node with no training
edge has length one. The walks go to gensim `Word2Vec` (CBOW or skip-gram, chosen on validation
data; 5 negative samples, one worker).

### Text autoencoder

Counts are weighted by inverse document frequency and each paper's vector scaled to unit length.
A random share of the words is dropped, and a linear encoder and decoder learn to restore the full
vector under a cosine-distance loss (Adam, learning rate 0.003, 30 epochs, batches of 256). The
text view is the encoder's output on the complete input. It uses no edges.

### Bayesian CCA, one noise level per view (`graphcca`)

The two views `X_1` (text) and `X_2` (links), each with its column means removed and rescaled to
unit root-mean-square, share a latent variable `z`:

```
z ~ N(0, I_K)
x_m = A_m z + noise,   noise ~ N(0, I / tau_m)
column k of A_m ~ N(0, I / alpha_mk)
alpha_mk, tau_m ~ Gamma(1e-5, 1e-5)
```

The `alpha` prior (automatic relevance determination) shrinks latent columns that a view does not
need. Inference is mean-field variational Bayes. With `N` nodes, `D_m` the width of view `m` and
`S = <Z><Z>' + N Sigma_z`, each iteration updates:

```
Sigma_Am   = (diag(alpha_m) + tau_m S)^-1
<A_m>      = tau_m X_m <Z>' Sigma_Am
<A_m'A_m>  = <A_m>'<A_m> + D_m Sigma_Am
Sigma_z    = (I + sum_m tau_m <A_m'A_m>)^-1
<Z>        = Sigma_z sum_m tau_m <A_m>' X_m
alpha_mk   = (1e-5 + D_m/2) / (1e-5 + <A_m'A_m>_kk / 2)
tau_m      = (1e-5 + N D_m/2) / (1e-5 + E_m/2)
E_m        = ||X_m||^2 + tr(<A_m'A_m> S) - 2 tr(<A_m> <Z> X_m')
```

Variational Bayes finds a local optimum, and relevance determination can switch dimensions off
before the loadings have formed. So `<Z>` starts from the principal components of the two views
together, and `alpha` is held at 0.001 for the first 100 iterations. After that, iteration stops
when the lower bound changes by less than 1e-6 of its size. The embedding is `<Z>`. A paper with
only one view gets its latent variable from that view:

```
z = tau_m x_m' <A_m> (I + tau_m <A_m'A_m>)^-1
```

### Bayesian CCA, full noise covariance (`graphcca shared`)

The model is the same except for the noise, which is correlated within a view:

```
x_m = A_m z + noise,   noise ~ N(0, P_m^-1),   P_m ~ Wishart(D_m, 1000 I)
```

Rows and columns of `A_m` are then coupled in `q(A_m)`. Its mean solves
`P S A + A diag(alpha_m) = P X_m <Z>'`, which separates in the eigenbases of the noise precision
`<P_m>` and of `diag(alpha_m)^-1/2 S diag(alpha_m)^-1/2`. The posterior of `P_m` is a Wishart with
`D_m + N` degrees of freedom, and the lower bound has a closed form, which the tests check never
falls. The updates start from the maximum-likelihood solution (ordinary CCA), since they converge
slowly from elsewhere.

The embedding is read in canonical coordinates. From the fitted covariances `A_m A_m' + P_m^-1`
and `A_1 A_2'` come canonical directions with correlations `r_k`, and each paper gets variates
`u_k` (text) and `v_k` (links):

```
e_k = w_k (u_k + v_k) / sqrt(2 (1 + r_k)),     w_k = sqrt(r_k / (1 - r_k^2))  ("agreement")
                                               w_k = 1                        ("flat")
```

The agreement weight comes from the likelihood ratio of a linked against an unlinked pair under a
Gaussian model, where a direction on which linked papers correlate by `l` has its product weighted
by `l / (1 - l^2)`. The correlation between the two views stands in for `l`, which is unknown
without labels. On held-out links the two rise together across directions (rank correlation
0.90 to 0.98 on the three datasets, on separate development splits). A paper with text alone gets
`w_k u_k`.

**+ views** is `[u(e), a u(x_1), b u(x_2)]`, where `e` is either embedding, `u` scales each paper's
block to unit length and `a`, `b` are chosen on validation data.

### Scoring

- **Unsupervised:** cosine similarity of two nodes' vectors (some baselines may also use their own
  score, listed below).
- **Trained:** the best on validation data of the unsupervised score, a **metric** predictor
  (cosine after a learned linear map that starts as the identity) and a **tanh** predictor (one
  shared tanh layer, dot product). Both use dropout 0.2, Adam, up to 150 epochs, fresh random
  negatives each epoch mixed with a chosen share of two-hop ones, and keep the weights with the
  best validation AUC. Plain word vectors are as wide as the vocabulary and are not trained on.
- **Adamic-Adar:** the sum of `1 / log(degree)` over common neighbours in the training graph.

### Baselines

Each is run on the training graph of the same split, with the settings below chosen on validation
data. The published ones keep their papers' training lengths.

| Baseline | What it learns from | Training |
|---|---|---|
| GAE ([Kipf and Welling, 2016](https://arxiv.org/abs/1611.07308)), links only or links and words | two graph convolutions that reconstruct links | 300 steps, best validation step kept |
| VGAE, same paper | the variational form | 1,000 steps |
| ARGA, ARVGA ([Pan et al., 2018](https://arxiv.org/abs/1802.04407)) | GAE and VGAE with an adversarial prior | 200 and 1,000 steps (Pubmed 500), the paper's layer sizes |
| DGI ([Velickovic et al., 2019](https://arxiv.org/abs/1809.10341)) | agreement between nodes and a graph summary | early stopping on its own loss |
| GALA ([Park et al., 2019](https://arxiv.org/abs/1908.02441)) | a symmetric graph autoencoder; a link loss for link tasks | 500 steps |
| Graph2Gauss ([Bojchevski and Guennemann, 2018](https://arxiv.org/abs/1707.03815)) | a Gaussian per node, ranked by hop distance | its validation stopping |
| TADW ([Yang et al., 2015](https://www.ijcai.org/Proceedings/15/Papers/299.pdf)) | factorises the walk matrix with text features | 20 alternating steps |
| node2vec ([Grover and Leskovec, 2016](https://arxiv.org/abs/1607.00653)) | biased walks; `p = q = 1` is DeepWalk | its 10 walks of length 80 |
| DeepWalk + words | DeepWalk (128 numbers, 10 walks of length 80) joined with tf-idf words | – |
| DeepWalk + links | DeepWalk trained further to score linked pairs higher | – |
| autoencoder + links | the text autoencoder with a link loss added | 30 epochs |

GAE, VGAE, ARGA, ARVGA and GALA rank a pair by their own inner product as well as by the scorers
above, and Graph2Gauss by its own energy.

**Classical cca + views** is graphcca + views with ordinary CCA in the middle. It shows what the
Bayesian model adds and is not counted as a baseline.

### Tasks

- **Link prediction:** as above, without supervision and with a trained scorer.
- **New papers:** 10% of papers lose every link. Everything is fitted on the other 90%, and a new
  paper is placed from its text alone. "graphcca + text" keeps the text view next to the latent.
  "concat, links imputed from text" predicts the missing DeepWalk vector by ridge regression.
  node2vec, GAE on links only and the DeepWalk baselines need a paper's links, so are left out.
- **Node classification:** embeddings are learned without labels, then logistic regression uses the
  standard split (20 labelled papers per class, 500 validation, 1,000 test).
- **Node clustering:** k-means on the classification embeddings, with as many clusters as topics,
  scored by normalised mutual information (NMI) with the topics.

## Experimental setup

### Datasets

Standard Planetoid files, included in `data/planetoid/`.

| | Cora | Citeseer | Pubmed |
|---|---|---|---|
| Nodes (papers) | 2,708 | 3,327 | 19,717 |
| Features (vocabulary) | 1,433 | 3,703 | 500 |
| Undirected edges | 5,278 | 4,552 | 44,324 |
| Classes | 7 | 6 | 3 |
| Training / validation / test edges | 4,488 / 263 / 527 | 3,870 / 227 / 455 | 37,676 / 2,216 / 4,432 |
| Test runs | 10 | 10 | 5 |

### Protocol

- **Tuning** uses validation data from seeds 0 to 2 (Pubmed: 0 and 1). First each view's settings
  are chosen by how well that view does alone, so no combining method picks its own inputs. Then
  every method's settings and scorer are chosen for each task and each kind of negative pair.
- **Testing** uses seeds from 300 upward, whose edge splits and new-paper splits played no part in
  any choice. All methods in a run are scored on the same pairs. GALA and ARVGA are slow to train
  and are tested on the first 5 (Cora) or 3 (Citeseer, Pubmed) splits only.
- **GraphCCA's variant is fixed in advance:** "graphcca shared + views", and "graphcca shared +
  text" for new papers. The baseline it is set against is the one that did best on test, which
  favours the baselines.
- For new papers, the validation papers are drawn from those the test split leaves known.
- The choices made are saved in `configs/tuned/`.

### Settings tried

| Setting | Values |
|---|---|
| Text autoencoder size, share of words dropped | 64, 128; 0.3, 0.5, 0.7 |
| DeepWalk size, CBOW or skip-gram, epochs | 50, 128; both (Cora); epochs 5, and 30 on Citeseer |
| CCA latent size | 16, 32, 64 (classical CCA and graphcca shared capped at the DeepWalk size) |
| Weighting of shared directions (graphcca shared) | agreement, flat |
| Weight of the text / link view in "+ views" | 0.5, 1, 2, 4, 8 / 0, 0.5, 1 |
| Weight of the link view in concat | 0.25, 0.5, 1, 2 |
| Text weight for new papers, ridge penalty | 0.5, 1, 2, 4; 0.1, 1, 10 |
| Share of two-hop negatives when training a predictor | 0, 0.5, 1 (tanh: 0, 1) |
| GAE on links: layer sizes | 32-16, 64-32, 128-64 |
| GAE and VGAE with words: layer sizes, input | 32-16, 64-32; words, tf-idf |
| DGI size | 256, 512 (Pubmed: 256) |
| GALA link-loss weight (layers 256-128) | link prediction 1,000, 10,000; new papers 0, 10,000; else 0 |
| Graph2Gauss hops | 1, 2, 3 |
| TADW size, penalty | 80, 160; 0.2, 1 |
| node2vec (p, q) | (1, 1), (0.25, 0.25), (4, 0.25), (4, 1), (4, 4) |
| DeepWalk + words: weight of the words | 0.5, 1, 2 |
| DeepWalk + links: size, share of two-hop negatives | 50, 128 (Pubmed: 128); 0, 0.5 |
| Autoencoder + links: size, weight of the link loss, share of two-hop negatives | 64, 128; 0.5, 1, 2; 0, 0.5 |

DeepWalk uses 25 walks of length 100 per node (Pubmed: 10) and window 10. Pubmed tries CBOW only.

### Views chosen

| | Cora | Citeseer | Pubmed |
|---|---|---|---|
| Text size, words dropped | 64, 0.5 | 128, 0.7 | 128, 0.7 |
| DeepWalk | 50, skip-gram | 50, CBOW, 5 epochs | 50, CBOW |

### Environment

CPU only, 4 cores, one thread per process. The comparison is about 43 core-hours, which is
11 hours or so with four runs side by side. Python 3.13, torch 2.16.0, gensim 4.4.0, numpy 2.5.5,
scipy 1.18.1, networkx 3.7, scikit-learn 1.10.0.

## Results

All values are means over the test splits. Link scores are ROC AUC, where 0.5 is chance.
† marks methods tested on fewer splits (5 on Cora, 3 on Citeseer and Pubmed). Standard deviations
and average precision are in `results/*.md`, and the splits won in
[results/comparison.md](results/comparison.md).

### GraphCCA against the best baseline

Each cell is **GraphCCA / best baseline**, the latter picked on test from the building blocks,
published methods and citation-trained methods, and both averaged over the splits that baseline
ran on. Bold marks the side that is ahead by more than 0.005.

| Setting | Cora | Citeseer | Pubmed |
|---|---|---|---|
| Links, unsupervised, random | 0.946 / 0.943 gala | 0.959 / **0.969** autoencoder + links | 0.952 / **0.965** vgae (links + words) |
| Links, unsupervised, two-hop | 0.677 / **0.754** autoencoder + links | 0.727 / **0.792** autoencoder + links | 0.632 / **0.712** autoencoder + links |
| Links, trained, random | 0.944 / **0.950** dgi | 0.974 / 0.973 concat | 0.960 / 0.965 vgae (links + words) |
| Links, trained, two-hop | 0.740 / **0.746** autoencoder + links | 0.771 / **0.792** autoencoder + links | 0.694 / **0.712** autoencoder + links |
| New papers, random | **0.897** / 0.886 gala | 0.949 / **0.956** autoencoder + links | 0.939 / **0.946** autoencoder + links |
| New papers, two-hop | 0.640 / **0.652** autoencoder + links | 0.680 / **0.702** autoencoder + links | 0.640 / **0.669** autoencoder + links |
| Classification (accuracy) | 0.799 / **0.818** dgi | 0.661 / **0.711** dgi | 0.774 / **0.827** graph2gauss |
| Clustering (NMI) | **0.569** / 0.554 classical cca | 0.386 / **0.435** dgi | 0.262 / **0.344** graph2gauss |

Of 24 settings, GraphCCA is ahead in 2, level in 3 and behind in 19. The embedding alone
("graphcca shared", without the views beside it) is ahead in none, level in 3 and behind in 21.

Against narrower sets of rivals, counting the same 24 settings:

| GraphCCA against | Ahead | Level | Behind |
|---|---|---|---|
| the best of its own building blocks | 11 | 7 | 6 |
| concat (for new papers, with imputed links) | 16 | 5 | 3 |
| autoencoder + links | 6 | 4 | 14 |
| the best of every baseline | 2 | 3 | 19 |

### Link prediction, random non-edges

| Method | Cora unsup. | Cora trained | Citeseer unsup. | Citeseer trained | Pubmed unsup. | Pubmed trained |
|---|---|---|---|---|---|---|
| words | 0.799 | – | 0.889 | – | 0.890 | – |
| tf-idf words | 0.801 | – | 0.897 | – | 0.893 | – |
| text view (autoencoder) | 0.849 | 0.907 | 0.929 | 0.972 | 0.915 | 0.945 |
| deepwalk | 0.807 | 0.875 | 0.693 | 0.763 | 0.788 | 0.840 |
| concat | 0.889 | 0.941 | 0.937 | 0.973 | 0.930 | 0.958 |
| classical cca | 0.928 | 0.932 | 0.929 | 0.938 | 0.932 | 0.946 |
| graphcca shared | 0.941 | 0.941 | 0.940 | 0.939 | 0.949 | 0.949 |
| graphcca | 0.924 | 0.927 | 0.941 | 0.942 | 0.921 | 0.957 |
| **graphcca shared + views** | 0.943 | 0.944 | 0.959 | 0.974 | 0.952 | 0.960 |
| graphcca + views | 0.928 | 0.940 | 0.956 | 0.973 | 0.934 | 0.961 |
| classical cca + views | 0.918 | 0.942 | 0.951 | 0.974 | 0.941 | 0.960 |
| gae (links) | 0.847 | 0.851 | 0.778 | 0.778 | 0.845 | 0.845 |
| gae (links + words) | 0.923 | 0.923 | 0.940 | 0.941 | 0.965 | 0.965 |
| vgae (links + words) | 0.911 | 0.911 | 0.915 | 0.916 | 0.965 | 0.965 |
| arga | 0.912 | 0.912 | 0.931 | 0.932 | 0.964 | 0.964 |
| arvga † | 0.921 | 0.921 | 0.930 | 0.932 | 0.960 | 0.960 |
| dgi | 0.931 | 0.950 | 0.935 | 0.967 | 0.868 | 0.957 |
| gala † | 0.943 | 0.943 | 0.946 | 0.946 | 0.930 | 0.948 |
| graph2gauss | 0.929 | 0.938 | 0.950 | 0.953 | 0.950 | 0.950 |
| tadw | 0.895 | 0.938 | 0.952 | 0.970 | 0.917 | 0.954 |
| node2vec | 0.808 | 0.876 | 0.669 | 0.783 | 0.736 | 0.852 |
| deepwalk + words | 0.879 | 0.940 | 0.852 | 0.958 | 0.892 | 0.950 |
| deepwalk + links | 0.823 | 0.862 | 0.733 | 0.789 | 0.743 | 0.848 |
| autoencoder + links | 0.940 | 0.940 | 0.969 | 0.969 | 0.956 | 0.956 |
| Adamic-Adar | 0.721 | – | 0.665 | – | 0.646 | – |

### Link prediction, two-hop non-edges

| Method | Cora unsup. | Cora trained | Citeseer unsup. | Citeseer trained | Pubmed unsup. | Pubmed trained |
|---|---|---|---|---|---|---|
| words | 0.657 | – | 0.701 | – | 0.639 | – |
| tf-idf words | 0.669 | – | 0.726 | – | 0.640 | – |
| text view (autoencoder) | 0.674 | 0.735 | 0.728 | 0.777 | 0.632 | 0.688 |
| deepwalk | 0.507 | 0.583 | 0.401 | 0.501 | 0.400 | 0.413 |
| concat | 0.668 | 0.732 | 0.715 | 0.764 | 0.622 | 0.666 |
| classical cca | 0.641 | 0.688 | 0.611 | 0.663 | 0.605 | 0.607 |
| graphcca shared | 0.637 | 0.680 | 0.609 | 0.633 | 0.606 | 0.608 |
| graphcca | 0.604 | 0.684 | 0.594 | 0.686 | 0.637 | 0.674 |
| **graphcca shared + views** | 0.677 | 0.740 | 0.727 | 0.771 | 0.632 | 0.694 |
| graphcca + views | 0.674 | 0.736 | 0.727 | 0.771 | 0.640 | 0.695 |
| classical cca + views | 0.677 | 0.738 | 0.727 | 0.770 | 0.632 | 0.694 |
| gae (links) | 0.566 | 0.605 | 0.411 | 0.517 | 0.521 | 0.521 |
| gae (links + words) | 0.622 | 0.666 | 0.491 | 0.635 | 0.659 | 0.659 |
| vgae (links + words) | 0.615 | 0.658 | 0.457 | 0.632 | 0.666 | 0.666 |
| arga | 0.601 | 0.654 | 0.461 | 0.633 | 0.664 | 0.664 |
| arvga † | 0.625 | 0.655 | 0.473 | 0.628 | 0.654 | 0.654 |
| dgi | 0.620 | 0.722 | 0.476 | 0.717 | 0.452 | 0.673 |
| gala † | 0.704 | 0.679 | 0.666 | 0.663 | 0.590 | 0.590 |
| graph2gauss | 0.586 | 0.699 | 0.435 | 0.637 | 0.615 | 0.638 |
| tadw | 0.693 | 0.740 | 0.723 | 0.758 | 0.646 | 0.679 |
| node2vec | 0.513 | 0.603 | 0.395 | 0.513 | 0.365 | 0.388 |
| deepwalk + words | 0.599 | 0.718 | 0.566 | 0.704 | 0.558 | 0.636 |
| deepwalk + links | 0.609 | 0.609 | 0.475 | 0.503 | 0.363 | 0.383 |
| autoencoder + links | 0.754 | 0.746 | 0.792 | 0.792 | 0.712 | 0.712 |
| Adamic-Adar | 0.469 | – | 0.366 | – | 0.323 | – |

### Links of new papers, from text alone

| Method | Cora random | Cora two-hop | Citeseer random | Citeseer two-hop | Pubmed random | Pubmed two-hop |
|---|---|---|---|---|---|---|
| words | 0.797 | 0.644 | 0.883 | 0.670 | 0.893 | 0.640 |
| tf-idf words | 0.802 | 0.651 | 0.892 | 0.683 | 0.894 | 0.639 |
| text view (autoencoder) | 0.849 | 0.640 | 0.932 | 0.681 | 0.918 | 0.633 |
| concat, links imputed from text | 0.864 | 0.637 | 0.932 | 0.676 | 0.922 | 0.631 |
| graphcca shared | 0.895 | 0.611 | 0.921 | 0.637 | 0.934 | 0.629 |
| graphcca | 0.878 | 0.596 | 0.940 | 0.653 | 0.913 | 0.636 |
| **graphcca shared + text** | 0.902 | 0.640 | 0.949 | 0.680 | 0.939 | 0.640 |
| graphcca + text | 0.885 | 0.639 | 0.949 | 0.680 | 0.925 | 0.638 |
| gae (links + words) | 0.846 | 0.559 | 0.923 | 0.570 | 0.933 | 0.609 |
| vgae (links + words) | 0.827 | 0.551 | 0.894 | 0.544 | 0.928 | 0.618 |
| arga | 0.822 | 0.543 | 0.909 | 0.556 | 0.934 | 0.615 |
| arvga † | 0.815 | 0.545 | 0.890 | 0.550 | 0.924 | 0.603 |
| dgi | 0.870 | 0.584 | 0.918 | 0.593 | 0.884 | 0.577 |
| gala † | 0.886 | 0.556 | 0.925 | 0.570 | 0.904 | 0.594 |
| graph2gauss | 0.868 | 0.554 | 0.920 | 0.554 | 0.935 | 0.608 |
| tadw | 0.870 | 0.648 | 0.940 | 0.673 | 0.914 | 0.646 |
| autoencoder + links | 0.887 | 0.652 | 0.956 | 0.702 | 0.946 | 0.669 |

### Node classification and clustering

| Method | Cora accuracy | Citeseer accuracy | Pubmed accuracy | Cora NMI | Citeseer NMI | Pubmed NMI |
|---|---|---|---|---|---|---|
| words | 0.604 | 0.627 | 0.739 | 0.161 | 0.216 | 0.312 |
| tf-idf words | 0.616 | 0.579 | 0.708 | 0.335 | 0.367 | 0.300 |
| text view (autoencoder) | 0.690 | 0.661 | 0.746 | 0.365 | 0.399 | 0.260 |
| deepwalk | 0.718 | 0.433 | 0.582 | 0.457 | 0.140 | 0.176 |
| concat | 0.788 | 0.670 | 0.760 | 0.547 | 0.396 | 0.267 |
| classical cca | 0.767 | 0.517 | 0.761 | 0.554 | 0.219 | 0.228 |
| graphcca shared | 0.787 | 0.543 | 0.765 | 0.559 | 0.255 | 0.199 |
| graphcca | 0.769 | 0.669 | 0.771 | 0.514 | 0.368 | 0.245 |
| **graphcca shared + views** | 0.799 | 0.661 | 0.774 | 0.569 | 0.386 | 0.262 |
| graphcca + views | 0.786 | 0.672 | 0.751 | 0.535 | 0.390 | 0.261 |
| classical cca + views | 0.787 | 0.661 | 0.760 | 0.551 | 0.398 | 0.268 |
| gae (links) | 0.599 | 0.390 | 0.619 | 0.315 | 0.097 | 0.170 |
| gae (links + words) | 0.760 | 0.674 | 0.802 | 0.465 | 0.331 | 0.316 |
| vgae (links + words) | 0.750 | 0.632 | 0.785 | 0.451 | 0.286 | 0.277 |
| arga | 0.746 | 0.672 | 0.805 | 0.468 | 0.350 | 0.312 |
| arvga † | 0.762 | 0.660 | 0.773 | 0.476 | 0.317 | 0.261 |
| dgi | 0.818 | 0.711 | 0.797 | 0.548 | 0.435 | 0.268 |
| gala † | 0.791 | 0.690 | 0.782 | 0.454 | 0.404 | 0.303 |
| graph2gauss | 0.768 | 0.705 | 0.827 | 0.536 | 0.403 | 0.344 |
| tadw | 0.728 | 0.661 | 0.743 | 0.448 | 0.404 | 0.270 |
| node2vec | 0.719 | 0.526 | 0.746 | 0.467 | 0.243 | 0.297 |
| deepwalk + words | 0.768 | 0.640 | 0.777 | 0.514 | 0.274 | 0.303 |
| deepwalk + links | 0.713 | 0.511 | 0.731 | 0.446 | 0.218 | 0.298 |
| autoencoder + links | 0.758 | 0.650 | 0.810 | 0.507 | 0.359 | 0.295 |

### Where the gain of graphcca shared comes from

Ordinary CCA can be given the same coordinates and weighting (`scripts/weighting_control.py`, same
settings and splits). Unsupervised link AUC on random pairs, **Bayesian / ordinary CCA**:

| Embedding | Cora | Citeseer | Pubmed |
|---|---|---|---|
| graphcca shared | 0.941 / 0.942 | 0.940 / 0.944 | 0.949 / 0.947 |
| graphcca shared + views | 0.943 / 0.945 | 0.959 / 0.958 | 0.952 / 0.950 |

Unweighted classical CCA scores 0.928, 0.929 and 0.932. The two fits are within 0.004 of each
other, and neither is ahead on all three datasets. The gain over unweighted CCA comes from keeping
only shared directions and weighting them, not from Bayesian inference.

### What the way of fitting contributes to the one-noise-level model

The same model, priors and views, with and without the warmed start and the mean term
(`scripts/ablation.py`, five test splits, cosine similarity, the latent size of the link task). The
lower bound is the model's own objective; compare it between rows that treat the mean the same way.

**Cora**

| Fit | AUC, random | AUC, two-hop | Node accuracy | Dimensions used | Lower bound |
|---|---|---|---|---|---|
| random start | 0.923 | 0.563 | 0.776 | 12 | -389,795 |
| random start, mean term | 0.907 | 0.539 | 0.773 | 9 | -421,322 |
| warmed start | 0.926 | 0.582 | 0.774 | 16 | -388,627 |
| warmed start, mean term (used) | 0.927 | 0.582 | 0.779 | 16 | -418,588 |

**Citeseer**

| Fit | AUC, random | AUC, two-hop | Node accuracy | Dimensions used | Lower bound |
|---|---|---|---|---|---|
| random start | 0.929 | 0.564 | 0.671 | 15 | -802,958 |
| random start, mean term | 0.919 | 0.494 | 0.663 | 8 | -823,958 |
| warmed start | 0.939 | 0.598 | 0.665 | 32 | -800,306 |
| warmed start, mean term (used) | 0.943 | 0.592 | 0.658 | 32 | -818,453 |

**Pubmed**

| Fit | AUC, random | AUC, two-hop | Node accuracy | Dimensions used | Lower bound |
|---|---|---|---|---|---|
| random start | 0.917 | 0.626 | 0.763 | 16 | -4,532,752 |
| random start, mean term | 0.921 | 0.626 | 0.768 | 15 | -4,619,102 |
| warmed start | 0.917 | 0.626 | 0.762 | 16 | -4,532,506 |
| warmed start, mean term (used) | 0.921 | 0.627 | 0.771 | 16 | -4,611,728 |

## Observations

- **The combination beats the parts it is made from, on random pairs without supervision.**
  GraphCCA is ahead of the best building block by 0.015 (Cora), 0.023 (Citeseer) and 0.020
  (Pubmed), in every split. For new papers the lead is 0.038, 0.017 and 0.017, again in every split.
- **It does not beat training the text view on citations.** The autoencoder with a link loss is the
  best baseline in 12 of the 24 settings. It reads the same words and links as GraphCCA. On random
  pairs without supervision it is level on Cora (0.940 against 0.943) and Pubmed (0.956 against
  0.952) and ahead on Citeseer (0.969 against 0.959, every split).
- **Two-hop pairs go to the citation-trained autoencoder.** Without supervision it leads GraphCCA
  by 0.077, 0.065 and 0.080. GraphCCA is there at most 0.003 above its text view alone.
- **A trained predictor closes most of the gap on random pairs.** GraphCCA and concat then differ
  by 0.001 to 0.003.
- **Methods trained on the graph lead on the node tasks.** DGI (Cora, Citeseer) and Graph2Gauss (Pubmed)
  classify 0.019, 0.050 and 0.053 better than GraphCCA.
- **Graph autoencoders with words lead on Pubmed.** On random pairs GAE and VGAE reach 0.965
  against 0.952 without supervision. [Kipf and Welling (2016)](https://arxiv.org/abs/1611.07308)
  report 0.914 and 0.908 for VGAE on Cora and Citeseer on their own splits; here it scores 0.911
  and 0.915.
- **The weighting is what matters inside the model.** Directions on which text and links agree
  strongly are the ones on which linked papers agree, and weighting them accordingly beats treating
  them alike.
- **The one-noise-level model keeps private structure.** That helps on Citeseer, where its
  embedding alone is better than the shared one on new papers (0.940 against 0.921) and on node
  classification (0.669 against 0.543).

## Limits

- **Behind in most settings** once published and citation-trained methods are included.
- **The bar is the best of many.** The baseline in each cell is chosen by its test score out of up
  to 20, which favours the baselines.
- **Baseline searches are small.** Each grid has 1 to 12 settings, ARGA and ARVGA use the paper's
  layer sizes only, and the GALA layer widths are a choice, since the paper's supplement was not
  available.
- **Slow baselines have fewer splits.** GALA and ARVGA have 3 to 5.
- **The model was designed on the same graphs.** The test splits are new, but the shared model was
  shaped by results on other splits of these three datasets.
- **The weighting uses a stand-in.** Agreement between views replaces agreement between linked
  papers. It does not fit two-hop pairs, and there is no guarantee where text and links agree on
  things that do not drive links.
- **Small validation sets** (227 to 263 edges on Cora and Citeseer) make the choice of settings
  noisy.
- **Weights at the edge of the range.** A text weight of 8, the largest tried, was chosen in several
  cells.
- **Narrow data.** Three citation networks with bag-of-words text. Pubmed has five splits and a
  smaller search.

## Gaps

- **Link supervision.** Neither view is fitted to predict links, and the strongest rival is.
- **Two-hop pairs:** GraphCCA improves on its text view alone by at most 0.006.
- **DeepWalk over-trust.** DeepWalk agrees far more across training links than across held-out
  links (cosine 0.91 against 0.61 on Cora, 0.83 against 0.36 on Citeseer, on development splits),
  so predictors trained on those links over-trust it. Retraining DeepWalk without each fifth of the
  links removes the mismatch but gains at most 0.004 on random pairs in development tests.
- **Node tasks:** on Pubmed GraphCCA ranks 9th of 20 in classification and 15th in clustering.

## Opportunities

Untested ideas. All change the method.

1. **A citation-trained text view** in place of the plain autoencoder, with CCA joining it to
   DeepWalk. The autoencoder with a link loss is the strongest baseline here.
2. **A likelihood over links**, so that one latent variable explains words and links together and
   the weighting no longer needs a stand-in.
3. **A likelihood that fits word counts** in place of the separate autoencoder.
4. **A text encoder** for the text view. It needs the papers' text, which these files do not have.

## Run it

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
pytest
python -m graphcca tune --config configs/cora.json --jobs 4               # choose GraphCCA's settings
python scripts/compare.py --jobs 4          # tune the baselines and test everything, many hours
python scripts/compare_report.py            # build the result tables
python scripts/ablation.py --jobs 4
python scripts/weighting_control.py --jobs 4
python scripts/reproduce.py --jobs 4        # published baselines, several hours
python scripts/reproduce_report.py
```

Use `citeseer.json` or `pubmed.json` to tune the other datasets. `compare.py` covers all three,
saves each finished piece and carries on where it stopped. `python -m graphcca run` tests GraphCCA
and its building blocks alone.

## Layout

```
configs/          one JSON file per experiment; tuned/ holds the chosen settings
data/planetoid/   Cora, Citeseer and Pubmed
src/graphcca/     data, splits, models, the tasks, tuning and the command line
scripts/          the comparison, the CCA ablation, the weighting control, the reproduction
tests/            data checks, split leakage, models and one short real tune and run
results/          metrics per seed and summary tables
docs/references/  background papers
```
