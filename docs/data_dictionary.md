# Data dictionary

All users, products, and interactions are fictional. Dates make chronological validation possible but do not represent real customers.

| Field | Type / units | Description | Role |
|---|---|---|---|
| `user_id` | string | Unique fictional customer, `U00001` onward | History and evaluation key |
| `preferred_categories` | two category names | Latent preferences used by the event simulator | Generation only |
| `customer_since` | timestamp | Fictional customer start date | Descriptive only |
| `product_id` | string, P001–P060 | Unique fictional product identifier | Ranking and graph key |
| `product_name` | string | Unique fictional product name | Display |
| `category` | Audio / Home / Outdoors / Fitness / Learning / Games | Product category | Diversity and network grouping |
| `price_usd` | USD, 15–250 | Fictional product price | Product detail only |
| `base_popularity` | positive weight | Latent event-sampling preference | Generation only |
| `event_id` | string, EV-0000001 onward | Unique timestamped interaction identifier | Leakage check |
| `timestamp` | datetime | Fictional purchase time | Chronological ordering |
| `event_type` | purchase | Interaction type | Schema |
| `is_repeat` | Boolean | Product appeared earlier in the same user's history | Repeated-interaction check |
| `item_counts` | integer users | Number of training users with each product | Cosine denominator and popularity |
| `similarities` | matrix, 0–1 | Item-item cosine values learned from earlier events only | Relevance and graph edges |
| `relevance_score` | float | Strongest item-to-history link plus popularity prior | Base ranking |
| `diversity_penalty` | float, 0–1 | Category redundancy or similarity to already selected items | MMR subtraction |
| `mmr_score` | float | `(1 − weight) × relevance − weight × penalty` | Reranking score |
| `nearest_owned_id` | product ID or null | Owned item with strongest candidate similarity | Recommendation reason |
| `reason` | string | Similarity, popularity fallback, or added-diversity explanation | Ranked list |
| `rank_relevance` | nullable integer | Rank at 0% diversity | Comparison |
| `rank_diversity` | nullable integer | Rank at current diversity weight | Comparison |
| `in_relevance` / `in_diversity` | Boolean | Product membership in each top-five list | Added/removed filters |
| `target_product` | product ID | First-time acquisition held out for evaluation | Recall target |
| `hit` | Boolean | Target appears in the top K suggestions | Recall calculation |

## Generation assumptions

- Users have two preferred categories. Most choices use those categories, with category and product noise.
- Repeated interactions occur with probability 0.24 when a user already owns products.
- If the final event would be repeated, it is replaced with a previously unowned product so every eligible holdout is a first-time acquisition.
- The final user is intentionally left without events. Products and base popularity are stable across dataset scales for the same seed.

## Missingness, noise, and edge cases

The default generator creates **no missing values**. One-event users stay in training and have no holdout target. No-history users receive popularity fallback. Previously owned items are always excluded. Exact ties resolve by ascending product ID. Empty or small unowned catalogs return fewer than five suggestions, including zero when appropriate. Invalid seeds, user counts, K values, and diversity weights raise explicit errors.
