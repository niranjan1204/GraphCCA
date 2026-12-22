# GraphCCA: adding side information to graph node embeddings

## Question

A graph embedding such as DeepWalk sees only who links to whom. Citation networks also carry the
words of each paper. Does combining the two views with Bayesian canonical correlation analysis
(CCA) do better than either view alone, or than gluing them together?

## Method

**GraphCCA** has two inputs for every paper:

1. a **link view**: 50-dimensional DeepWalk vectors learned from the training graph;
2. a **text view**: the tf-idf bag of words compressed by a denoising autoencoder.

Bayesian CCA finds a latent variable that explains both. That latent variable is the **graphcca**
embedding. **graphcca + views** keeps each paper's two views next to it, weighted, so that what
only one view knows is not lost in the shared summary.

Three tasks test it:

- **Link prediction**: find held-out links between known papers.
- **New papers**: find the links of a paper from its text alone.
- **Node classification**: predict a paper's topic from its embedding.

The **building blocks** it has to beat are the words, the text view, DeepWalk, the two views joined
(concat) and classical CCA. Graph autoencoders (GAE, VGAE) and Adamic-Adar are outside references.
Every method is tuned on validation data in the same way and scored on splits that played no part
in the tuning.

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
| `link_task.py`, `new_node_task.py`, `node_task.py` | the three tasks |
| `tuning.py`, `pipeline.py`, `cli.py`, `report.py` | choosing settings, test runs, tables |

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

### Bayesian CCA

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

**graphcca + views** is `[u(z), a u(x_1), b u(x_2)]`, where `u` scales each paper's block to unit
length and `a`, `b` are chosen on validation data.

### Scoring

- **Unsupervised:** cosine similarity of two nodes' vectors (GAE and VGAE may use their own dot
  product).
- **Trained:** the best on validation data of the unsupervised score, a **metric** predictor
  (cosine after a learned linear map that starts as the identity) and a **tanh** predictor (one
  shared tanh layer, dot product). Both use dropout 0.2, Adam, up to 150 epochs, fresh random
  negatives each epoch mixed with a chosen share of two-hop ones, and keep the weights with the
  best validation AUC. Word vectors are as wide as the vocabulary and are not trained on.
- **Adamic-Adar:** the sum of `1 / log(degree)` over common neighbours in the training graph.

### Baselines and tasks

- **GAE and VGAE**, after Kipf and Welling (2016): two graph convolutions, 300 epochs, best
  validation epoch kept. GAE sees links only; VGAE also gets the tf-idf words.
- **classical cca + views** is the same as graphcca + views with ordinary CCA in the middle, to show
  what the Bayesian model adds.
- **New papers:** 10% of papers lose every link. Both views and CCA are fitted on the other 90%, and
  a new paper is placed from its text alone. "graphcca + text" keeps the text view next to the
  latent. "concat, links imputed from text" predicts the missing DeepWalk vector by ridge
  regression.
- **Node classification:** embeddings are learned without labels, then logistic regression uses the
  standard split (20 labelled papers per class, 500 validation, 1,000 test).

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
- **Testing** uses seeds from 100 upward, whose edge splits and new-paper splits played no part in
  any choice. All methods in a run are scored on the same pairs.
- For new papers, the validation papers are drawn from those the test split leaves known.
- The choices made are saved in `configs/tuned/`.

### Settings tried

| Setting | Values |
|---|---|
| Text autoencoder size, share of words dropped | 64, 128; 0.3, 0.5, 0.7 |
| DeepWalk size, CBOW or skip-gram, epochs | 50, 128; both (Cora); epochs 5, and 30 on Citeseer |
| CCA latent size | 16, 32, 64 (classical CCA capped at the DeepWalk size) |
| Weight of the text / link view in "+ views" | 0.5, 1, 2, 4, 8 / 0, 0.5, 1 |
| Weight of the link view in concat | 0.25, 0.5, 1, 2 |
| Text weight for new papers, ridge penalty | 0.5, 1, 2, 4; 0.1, 1, 10 |
| GAE and VGAE layer sizes | 32-16, 64-32, 128-64 |
| Share of two-hop negatives when training a predictor | 0, 0.5, 1 (tanh: 0, 1) |

DeepWalk uses 25 walks of length 100 per node (Pubmed: 10) and window 10. Pubmed tries CBOW only.

### Views chosen

| | Cora | Citeseer | Pubmed |
|---|---|---|---|
| Text size, words dropped | 64, 0.5 | 128, 0.7 | 128, 0.7 |
| DeepWalk | 50, skip-gram | 50, CBOW, 5 epochs | 50, CBOW |

### Environment

CPU only, 4 cores, one thread per process. One test run of all three tasks took about 13 minutes on
Cora, 6 on Citeseer and 17 on Pubmed, with four running side by side. Python 3.13, torch 2.16.0,
gensim 4.4.0, numpy 2.5.5, scipy 1.18.1, networkx 3.7, scikit-learn 1.10.0.

## Results

All values are means over the test runs. Link scores are ROC AUC, where 0.5 is chance. Standard
deviations and average precision are in `results/*.md`.

### GraphCCA against the best building block

Each cell is **GraphCCA / best building block**, the latter picked as the highest on test, which
favours the baselines. GraphCCA here is "+ views" (for new papers, "+ text"). Bold marks the side
that is ahead by more than 0.005.

| Setting | Cora | Citeseer | Pubmed |
|---|---|---|---|
| Links, unsupervised, random | 0.927 / 0.926 classical CCA | **0.955** / 0.929 concat | 0.935 / 0.933 classical CCA |
| Links, unsupervised, two-hop | 0.675 / 0.675 text view | 0.725 / 0.726 text view | 0.643 / 0.642 words |
| Links, trained, random | 0.937 / 0.937 concat | 0.971 / 0.969 concat | 0.961 / 0.957 concat |
| Links, trained, two-hop | 0.733 / 0.733 text view | 0.770 / 0.772 text view | **0.695** / 0.688 text view |
| New papers, random | **0.884** / 0.863 concat | **0.949** / 0.932 concat | 0.926 / 0.924 concat |
| New papers, two-hop | 0.635 / **0.651** tf-idf words | 0.683 / **0.693** tf-idf words | 0.639 / 0.639 words |
| Node classification (accuracy) | 0.787 / 0.787 concat | 0.672 / **0.681** concat | 0.758 / 0.760 concat |

Of 21 settings, GraphCCA is ahead in 4, level in 14 and behind in 3. The latent alone ("graphcca",
without the views beside it) is ahead in 4, level in 3 and behind in 14.

### Link prediction, random non-edges

| Method | Cora unsup. | Cora trained | Citeseer unsup. | Citeseer trained | Pubmed unsup. | Pubmed trained |
|---|---|---|---|---|---|---|
| words | 0.798 | – | 0.885 | – | 0.890 | – |
| tf-idf words | 0.806 | – | 0.891 | – | 0.894 | – |
| text view (autoencoder) | 0.852 | 0.903 | 0.923 | 0.969 | 0.916 | 0.944 |
| deepwalk | 0.794 | 0.865 | 0.682 | 0.752 | 0.791 | 0.842 |
| concat | 0.888 | 0.937 | 0.929 | 0.969 | 0.931 | 0.957 |
| classical CCA | 0.926 | 0.930 | 0.927 | 0.939 | 0.933 | 0.946 |
| **graphcca** | 0.920 | 0.921 | 0.942 | 0.942 | 0.922 | 0.956 |
| **graphcca + views** | 0.927 | 0.937 | 0.955 | 0.971 | 0.935 | 0.961 |
| classical CCA + views | 0.916 | 0.939 | 0.946 | 0.972 | 0.942 | 0.961 |
| gae (links only) | 0.844 | 0.844 | 0.780 | 0.780 | 0.846 | 0.846 |
| vgae (links + words) | 0.909 | 0.909 | 0.911 | 0.920 | 0.964 | 0.964 |
| adamic_adar | 0.717 | – | 0.669 | – | 0.645 | – |

### Link prediction, two-hop non-edges

| Method | Cora unsup. | Cora trained | Citeseer unsup. | Citeseer trained | Pubmed unsup. | Pubmed trained |
|---|---|---|---|---|---|---|
| words | 0.655 | – | 0.697 | – | 0.642 | – |
| tf-idf words | 0.674 | – | 0.722 | – | 0.642 | – |
| text view (autoencoder) | 0.675 | 0.733 | 0.726 | 0.772 | 0.636 | 0.688 |
| deepwalk | 0.498 | 0.573 | 0.388 | 0.489 | 0.406 | 0.418 |
| concat | 0.668 | 0.731 | 0.712 | 0.759 | 0.627 | 0.666 |
| classical CCA | 0.633 | 0.682 | 0.612 | 0.663 | 0.610 | 0.608 |
| **graphcca** | 0.602 | 0.682 | 0.595 | 0.693 | 0.640 | 0.674 |
| **graphcca + views** | 0.675 | 0.733 | 0.725 | 0.770 | 0.643 | 0.695 |
| classical CCA + views | 0.676 | 0.733 | 0.725 | 0.769 | 0.636 | 0.693 |
| gae (links only) | 0.558 | 0.586 | 0.403 | 0.496 | 0.523 | 0.523 |
| vgae (links + words) | 0.607 | 0.669 | 0.434 | 0.619 | 0.664 | 0.664 |
| adamic_adar | 0.461 | – | 0.364 | – | 0.326 | – |

### Links of new papers, from text alone

| Method | Cora random | Cora two-hop | Citeseer random | Citeseer two-hop | Pubmed random | Pubmed two-hop |
|---|---|---|---|---|---|---|
| words | 0.802 | 0.646 | 0.886 | 0.682 | 0.894 | 0.639 |
| tf-idf words | 0.804 | 0.651 | 0.893 | 0.693 | 0.895 | 0.639 |
| text view (autoencoder) | 0.848 | 0.636 | 0.931 | 0.685 | 0.919 | 0.634 |
| concat, links imputed from text | 0.863 | 0.633 | 0.932 | 0.679 | 0.924 | 0.631 |
| **graphcca** | 0.877 | 0.597 | 0.939 | 0.655 | 0.914 | 0.638 |
| **graphcca + text** | 0.884 | 0.635 | 0.949 | 0.683 | 0.926 | 0.639 |

### Node classification (test accuracy)

| Method | Cora | Citeseer | Pubmed |
|---|---|---|---|
| words | 0.604 | 0.627 | 0.739 |
| tf-idf words | 0.616 | 0.579 | 0.708 |
| text view (autoencoder) | 0.687 | 0.660 | 0.744 |
| deepwalk | 0.722 | 0.430 | 0.585 |
| concat | 0.787 | 0.681 | 0.760 |
| classical CCA | 0.770 | 0.526 | 0.759 |
| **graphcca** | 0.780 | 0.667 | 0.774 |
| **graphcca + views** | 0.787 | 0.672 | 0.758 |
| classical CCA + views | 0.783 | 0.668 | 0.759 |
| gae (links only) | 0.590 | 0.379 | 0.615 |
| vgae (links + words) | 0.757 | 0.601 | 0.776 |

### What the way of fitting CCA contributes

The same model, priors and views, with and without the warmed start and the mean term
(`scripts/ablation.py`, three test runs, cosine similarity, the latent size of the link task). The
lower bound is the model's own objective; compare it between rows that treat the mean the same way.

**Cora**

| Fit | AUC, random | AUC, two-hop | Node accuracy | Dimensions used | Lower bound |
|---|---|---|---|---|---|
| random start | 0.918 | 0.557 | 0.772 | 13 | -389,587 |
| random start, mean term | 0.904 | 0.526 | 0.778 | 8 | -421,394 |
| warmed start | 0.922 | 0.567 | 0.771 | 16 | -388,681 |
| warmed start, mean term (used) | 0.920 | 0.565 | 0.777 | 16 | -418,610 |

**Citeseer**

| Fit | AUC, random | AUC, two-hop | Node accuracy | Dimensions used | Lower bound |
|---|---|---|---|---|---|
| random start | 0.921 | 0.553 | 0.668 | 14 | -803,066 |
| random start, mean term | 0.907 | 0.484 | 0.672 | 8 | -824,203 |
| warmed start | 0.938 | 0.593 | 0.639 | 32 | -800,154 |
| warmed start, mean term (used) | 0.939 | 0.587 | 0.634 | 32 | -818,175 |

**Pubmed**

| Fit | AUC, random | AUC, two-hop | Node accuracy | Dimensions used | Lower bound |
|---|---|---|---|---|---|
| random start | 0.920 | 0.636 | 0.768 | 16 | -4,534,128 |
| random start, mean term | 0.923 | 0.635 | 0.767 | 15 | -4,621,114 |
| warmed start | 0.920 | 0.637 | 0.766 | 16 | -4,533,853 |
| warmed start, mean term (used) | 0.923 | 0.637 | 0.771 | 16 | -4,613,522 |

## Observations

- **GraphCCA is at its best without supervision and for unseen papers.** The latent alone beats
  every building block on Citeseer unsupervised links (0.942 against 0.929) and on new papers in
  Cora and Citeseer (0.877 against 0.863, 0.939 against 0.932). With the text view beside it, it is
  ahead on new papers in all ten runs on both.
- **The warmed start is what lets the mean term work.** From a random start, removing the means
  leaves 8 dimensions in use and costs link accuracy on Cora and Citeseer. Warmed, it costs next to nothing.
  The warmed start reaches a higher bound on all three; on Citeseer it adds 0.018 to link AUC and
  takes 0.034 off node accuracy, and Cora and Pubmed barely change.
- **A trained predictor removes most of the advantage.** The latent is a linear function of the two
  views, so a learned metric on their concatenation can express anything a learned metric on the
  latent can. Concat then ties or comes close.
- **Two-hop pairs are a text problem.** DeepWalk scores at or below chance on them without
  supervision, so mixing it in does harm. "graphcca + views" matches the text view only because a
  text weight of 8 (Cora, Citeseer) makes it almost the text view.
- **The text view is the stronger of the two.** It beats DeepWalk, raw words and tf-idf words on
  random pairs in all three datasets.
- **Bayesian against classical CCA.** For the latent alone on unsupervised links, the Bayesian
  model is better on Citeseer and worse on Cora and Pubmed. On node classification it is better on
  all three.
- **Against the graph autoencoder.** On random pairs, GraphCCA with its views is ahead of VGAE on
  Cora and Citeseer and behind it on Pubmed unsupervised (0.935 against 0.964). [Kipf and Welling
  (2016)](https://arxiv.org/abs/1611.07308) report 0.914 and 0.908 for VGAE on Cora and Citeseer
  on their own splits.

## Limits

- **Not consistently ahead.** It is behind on two-hop pairs for new papers in Cora and Citeseer and
  on Citeseer node classification.
- **Mostly ties.** In 14 of 21 settings the gap to the best building block is 0.005 or less.
- **Small validation sets** (227 to 263 edges on Cora and Citeseer) make the choice of settings
  noisy.
- **Weights at the edge of the range.** A text weight of 8, the largest tried, was chosen in several
  cells.
- **Only the splits are new.** The three datasets were studied while the method was developed.
  Node classification uses the standard fixed test nodes.
- **The warm-up is a heuristic.** It raises the lower bound, but in the ablation a higher bound does
  not always mean higher accuracy.
- **Narrow data.** Three citation networks with bag-of-words text. Pubmed has five runs and a
  smaller search.

## Gaps

- Hard negatives: GraphCCA improves on the text view alone by at most 0.007.
- Citeseer's link view is weak: DeepWalk scores 0.752 trained, against 0.805 in Kipf and Welling.
- Pubmed without supervision: VGAE is 0.03 ahead.

## Opportunities

Untested ideas. The first two change the method itself.

1. **A graph-aware third view** for the CCA, such as each paper's neighbours' text averaged over the
   training graph. It should be given to the baselines too.
2. **A supervised or graph-regularised CCA**, so that the latent is shaped by links as well as by
   the variance of the views.
3. **A likelihood that fits word counts** in place of the separate autoencoder.
4. **A text encoder** for the text view. It needs the papers' text, which these files do not have.

## Run it

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
pytest
python -m graphcca run --config configs/cora.json --seeds 10 --jobs 4     # test the saved choices
python -m graphcca tune --config configs/cora.json --jobs 4               # choose them again
python scripts/ablation.py --jobs 4
```

Use `citeseer.json` or `pubmed.json` for the other datasets (Pubmed: `--seeds 5`). Tuning takes a
few hours per dataset.

## Layout

```
configs/          one JSON file per experiment; tuned/ holds the chosen settings
data/planetoid/   Cora, Citeseer and Pubmed
src/graphcca/     data, splits, models, the three tasks, tuning and the command line
scripts/          the CCA ablation
tests/            data checks, split leakage, models and one short real tune and run
results/          metrics per seed and summary tables
docs/references/  background papers
```
