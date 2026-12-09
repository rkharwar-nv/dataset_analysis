# NVIDIA Kumo on retail data: plain-language summary

*The detailed technical version is in `REPORT.md`. This one is for non-specialists.*

## What we did, in one paragraph

We took 7 public retail datasets (real, anonymized data from H&M, Amazon, a European online retailer, Taobao, a Chicago grocery chain and a fresh-food retailer) and asked 19 business questions such as "which customers will stop buying?" or "how many cartons of orange juice will this store sell next week?". We sent each question to NVIDIA's Kumo models on build.nvidia.com. Then we checked Kumo's answers against **what actually happened** in a later time period that Kumo was never shown. To judge whether Kumo's answers were good, we compared them with two yardsticks that we built ourselves.

## What makes Kumo different

A normal prediction model has to be **built and trained** for each question: a data scientist designs inputs ("purchases in the last 30 days", "days since last visit"...), trains the model, tests it, and maintains it.

Kumo skips that. With each request you send a few thousand **worked examples** ("this customer, these purchases, did stop buying") plus the customers you want answers for, and it answers immediately. No training, no model to maintain.

We used two hosted Kumo models:

- **Kumo Relational**, which reads raw business tables directly (customers, orders, products) and follows the links between them.
- **Kumo Tabular**, which reads one prepared spreadsheet-style table.

A third model, Kumo Forecast, isn't hosted, so we ran it on our own machine.

## What we compared Kumo against (the "baselines")

**We built both yardsticks ourselves**, on the same data, using only information from before the period being predicted.

1. **An "expert team" model.** This is what a competent data-science team would build: a standard industry tool called LightGBM (free, open source, from Microsoft), with inputs we designed by hand for each dataset and trained on up to 300,000 past examples. This is the **tough bar**: if Kumo matches it, Kumo saves you the whole build-and-train effort.
2. **A simple rule of thumb.** What a business might use with no data science at all, for example "customers who bought recently will buy again", "next week will look like the average of the last 8 weeks" or "recommend the best sellers". This is the **minimum bar**: Kumo should clearly beat it.

**Full details of every expert model** (what data it learned from, every input it was given, and its settings) are in `BASELINES.md`.

**Published results:** for 4 of the questions (H&M and Amazon, from the RelBench research benchmark), a research paper has published scores. We list them for reference only; we did not rerun them, and they were measured on a larger test set.

## How to read the scores

- **Ranking questions** ("which customers are most likely to..."): the score runs from **0.5 (coin flip) to 1.0 (perfect)**. In retail, 0.65–0.75 is typical and useful; a few hundredths is a real difference.
- **Quantity questions** ("how many units..."): the score is the **average % error**. 0.35 means off by 35% on average, and lower is better. Above 1.0 means off by more than 100%.

## Results

### Customer questions

| Question | Kumo | Expert model (we built) | Rule of thumb (we built) | Verdict |
|---|---|---|---|---|
| Online retailer: which customers will stop buying in the next 2 weeks? | **0.69** | 0.68 | 0.65 | Kumo as good as the expert model |
| Online retailer: which customers will buy in key categories in the next 2 weeks? | **0.66** | 0.65 | 0.62 | Kumo slightly better |
| H&M: which customers will stop buying next week? | 0.67 | 0.68 | 0.50 | About equal (published research model: 0.70) |
| Amazon: which customers will stop buying in the next 3 months? | 0.64 | 0.69 | 0.50 | Expert model better |
| Amazon: which products will stop selling in the next 3 months? | 0.75 | 0.82 | 0.50 | Expert model better |
| Amazon beauty: which new review will be negative (1–2 stars)? | 0.67 | 0.69 | 0.65 | Close |
| Taobao: which shown product will the shopper click? | 0.53 | 0.59 | 0.53 | Kumo no better than the rule |
| H&M: top-12 product recommendations per customer | better than "best sellers" | better than Kumo | **"Re-buy what you bought" rule won** | Kumo not ready for this |

### Amount questions (spend, sales)

| Question | Result |
|---|---|
| H&M: how much will each product sell next week? | Most products sell nothing in a given week, and Kumo's amounts were about as good as guessing "zero". It did correctly spot **which** products would sell. The expert model cut the error roughly in half. |
| Amazon: how much will each customer spend in the next 3 months? | Kumo was better than a flat guess but less accurate than the expert model. |

### Demand and pricing questions

| Question | Kumo | Expert model | Rule of thumb | Verdict |
|---|---|---|---|---|
| Grocery orange juice: units per store and product next week | 56% error | 54% | 105% | About equal |
| Same, but forecasting 12 weeks ahead | 75% error | **43%** | 118% | Expert model clearly better |
| Fresh food: daily sales per store and product for the next 7 days | 35% error | 34% | 37% | About equal |
| Fresh food: how much would have sold if the shelf hadn't run empty? | **56% error** | 60% | 62% | **Kumo best** |
| Orange juice: what happens to sales if price goes up 10%? | sales drop ~18% | ~16% | – | Kumo's answer is realistic for this product |

## Bottom line

- **Kumo works best on "which customers will..." questions**, such as churn and likelihood to buy. It matched a hand-built expert model on 3 of the 7 ranking questions without any model building, and stayed close on most others.
- **It is a strong fast start, not always the final answer.** Where a team has already invested in a tuned model, that model was usually a little better.
- **It is good for short-term demand and "what if" questions** (next week's sales, price changes, sales lost to empty shelves), but not for 12-week forecasts that depend on a promotion calendar.
- **It struggles with "how much" questions where most answers are zero**, and with product recommendations. For those, ask "will they buy?" instead of "how much?", or keep existing methods.
- **Practical limit:** each request can carry about 30 MB, which is roughly 1,000–5,000 worked examples. Scoring millions of customers means many requests.

## What was sent to NVIDIA

Over 64 requests to build.nvidia.com we sent about 0.9 GB in total, each request under the 30 MB limit, and got answers for about 200,000 customers, products and store-weeks. Each request contained the worked examples, the linked history Kumo needs (for example each example customer's recent purchases), and the rows to answer. The per-request table is in `REPORT.md`, section 4.
