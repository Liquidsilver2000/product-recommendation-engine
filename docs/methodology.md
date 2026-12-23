# Methodology

## Question and scope

The project asks: **how much category diversity should a fictional shop trade against relevance when suggesting five unowned products?** It is an educational ranking simulation, not a deployed recommender or a sales, conversion, satisfaction, or revenue estimate.

## Synthetic catalog and events

`data/generate_data.py` creates 60 named products across Audio, Home, Outdoors, Fitness, Learning, and Games, with 10 products per category. Prices and latent base popularity are fictional. The default run simulates 1,500 users and 16,264 timestamped purchases, including 3,249 repeated interactions. Each user has two preferred categories; most events use those preferences with noisy product choices.

The final user, U01500, has no events and demonstrates cold-start behavior. One-event users remain in training but are not evaluated. All products, users, and events are fictional and contain no missing values.

## Per-user last-event holdout

Events are sorted by user, timestamp, and event ID. For users with at least two events, the last event is the holdout target and earlier events form training history. Each target is a first-time acquisition relative to that user's earlier owned set. Held-out event IDs are excluded from item-similarity fitting. The default split contains 14,825 training events and 1,439 first-acquisition targets.

## Item similarity and popularity baseline

For products \(i\) and \(j\), item counts are the number of training users with each product. Co-occurrence counts are the number of training users with both. Similarity is:

\[
\operatorname{sim}(i,j)=\frac{N_{ij}}{\sqrt{N_iN_j}}
\]

For a candidate and user history, relevance uses the strongest cosine link to an owned item plus a small log-popularity prior. A product with no direct link uses the popularity fallback. The **popularity baseline** ranks by log training user counts under the same owned-item exclusions. Product IDs break exact relevance ties in ascending order.

The product graph retains each item's two strongest positive-similarity edges for visualization. Graph layout uses a fixed seed.

## Diversity-aware reranking

Previously owned items are removed before ranking. The algorithm greedily selects up to five remaining products using:

\[
(1-\lambda)\operatorname{relevance}(i)-\lambda\operatorname{penalty}(i,S)
\]

where \(\lambda\) is the diversity weight. The penalty is 1 when a selected product shares the candidate's category, or 0.15 × item similarity otherwise. At 0%, this is relevance-only ranking. Reasons expose the nearest owned product, cosine strength, popularity fallback, and any added category diversity. Fewer than five items are returned when the unowned catalog is smaller.

## Metrics

- **Recall at five:** holdout first-time acquisitions appearing in the top five ÷ all eligible targets.
- **Catalog coverage:** unique products recommended to at least one holdout user ÷ all 60 products.
- **Category spread:** mean number of unique categories per top-five list.
- **Exposure-segment recall:** recall split at the median training product user count.

Every method uses the same targets and exclusions. Cold-start users have no holdout target and are demonstrated separately rather than included in recall.

## Default measured findings

Seed 42, 1,500 users, 60 products, 1,439 first-acquisition targets:

| Method | Diversity weight | Hits | Recall at five | Catalog coverage | Average categories |
|---|---:|---:|---:|---:|---:|
| Popularity baseline | 0% | 187 | 13.00% | 20.00% | 2.80 |
| Item similarity · relevance-only | 0% | 492 | 34.19% | 91.67% | 2.20 |
| Item similarity · diversity-aware | 35% | 260 | 18.07% | 76.67% | 5.00 |

For U00001, relevance-only suggestions are all Games. The 35% diversity list spans five categories, adding four products and removing four. This illustrates a trade-off rather than a universal improvement.

## Failure illustration and limitations

Relevance-only item similarity recalls 8.75% of lower-exposure targets versus 53.28% of higher-exposure targets. Sparse co-occurrence provides less evidence for niche products. Cold-start users have no item-to-history evidence and receive popularity fallback.

The simulator does not model price sensitivity, inventory, product text, seasonality, causality, or changing intent. Real recommendation systems need online evaluation, privacy and fairness review, monitoring, and business constraints that this educational project does not provide.
