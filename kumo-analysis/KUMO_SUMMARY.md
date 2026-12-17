# NVIDIA Kumo on retail data: summary of results

**Suggested subject:** Kumo on 7 retail datasets: strong on customer churn and short-term demand, not ready for recommendations or long-range forecasts

## In short

- We tested NVIDIA's Kumo models on **7 public retail datasets** and **19 business questions**. We checked every answer against what actually happened in a later period that no model was shown.
- **Kumo matched or beat a hand-built expert model** on customer churn and purchase likelihood for an online retailer, and on estimating sales lost to empty shelves. It **came close** on H&M churn, negative reviews and next-week demand. It needed no model building to get there.
- **Kumo is not ready** for "how much" questions where most answers are zero, 12-week forecasts, product recommendations or click prediction.

---

## 1. What we compared

Every question was answered three ways, and all three were scored on exactly the same customers, products or store-weeks.

### Rule of thumb: the minimum bar

**What it is:** a one-line rule a business could apply in a spreadsheet, with no data science. The rules don't come with the datasets: we picked a common, sensible rule for each question. For example:

- "The longer since a customer's last purchase, the more likely they've stopped buying."
- "Next week's sales will match the average of the last 8 weeks."
- "Recommend last week's best sellers."

For three questions (H&M customer churn, Amazon customer churn and Amazon product churn) we did not build a rule, so the table shows 0.50, the score of a coin flip. A "days since last activity" rule would likely score higher there (it scored 0.65 on Synerise churn), so treat those 0.50s as a floor, not a real rule.

**What it tells you:** if Kumo can't beat this, it adds no value.

**Compute:** none to speak of. It's a calculation over past sales that takes seconds.

### Expert model (LightGBM): the tough bar

**What it is:** our stand-in for what a data-science team would build. LightGBM is a free, open-source and very widely used prediction tool from Microsoft. We built one model per question in three steps:

1. **Designed the inputs by hand:** 4 to 37 facts per customer or product, such as purchases and spend over the last 7/30/90/365 days, days since the last purchase, price, promotion and store details.
2. **Trained it** on 35,000 to 300,000 past examples with known outcomes, all from before the prediction date.
3. **Scored** the test rows.

We built all 17 models ourselves for this study. Every input is listed in `BASELINES.md`.

**What it tells you:** if Kumo matches it, Kumo saves the team the design-and-train effort.

**Compute:** our own machine, a **4-core CPU with 16 GB of memory and no GPU**. Each model trained in **15–60 seconds**. The real cost is **people time**: designing, coding and checking the inputs for each new question typically takes a data scientist days to weeks.

### Kumo: the model being tested

**What it is:** a pre-trained "foundation model" for business data, from NVIDIA. Instead of being trained for each question, it is sent **1,000–10,000 past examples with known answers inside each request**, plus the rows to predict. It learns the pattern on the spot and answers. Nothing is trained or kept. We used three versions:

| Version | What it reads | Where it ran | Used for |
|---|---|---|---|
| **Kumo Relational** | Raw linked tables (customers, purchases, products), with no designed inputs | Hosted by NVIDIA on build.nvidia.com | Churn, purchase likelihood, spend, reviews, clicks, recommendations |
| **Kumo Tabular** | One flat table with the **same input columns as the expert model**, but only 10,000 examples | Hosted by NVIDIA on build.nvidia.com | Grocery and fresh-food demand, price sensitivity, empty-shelf sales |
| **Kumo Forecast** | Each product's own sales history only | Our own machine (not hosted) | 7-day and 12-week forecasts |

**Compute:**

- **Hosted Kumo (Relational and Tabular)** runs on NVIDIA's GPU servers. NVIDIA does not disclose the hardware, and we didn't need a GPU.
  - Our machine (the same 4-core CPU) prepares each request, mainly gathering each customer's related history.
  - **64 requests in total**, sent one at a time. Each took **about 3–20 seconds** to answer.
  - Altogether: **about 10 minutes waiting on NVIDIA** and **about 14 minutes of preparation** on our machine. We sent **0.9 GB** in total.
  - Each request is capped at **30 MB**, roughly 1,000–5,000 examples with their history. Larger jobs need many requests.
- **Kumo Forecast** ran on our 4-core CPU with no GPU, at about **0.7–2.5 seconds per product series**. That came to 43 minutes for 500 fresh-food series (two versions each) and 4 minutes for 186 orange-juice series. A GPU would be much faster.

### Side by side

| | Rule of thumb | Expert model (LightGBM) | Kumo |
|---|---|---|---|
| Needs a data scientist? | No | Yes: designs inputs, trains, maintains | No designed inputs for Relational; Tabular reused the expert inputs |
| Learns from | Nothing (fixed rule) | 35,000–300,000 past examples, trained in advance | 1,000–10,000 examples sent in each request |
| Where it runs | Anywhere | Our 4-core CPU, 15–60 s per model | NVIDIA's hosted GPUs (Relational, Tabular); our CPU (Forecast) |
| Effort per new question | Minutes | Days to weeks of people time | Describe the question and send the data |

---

## 2. How to read the scores

There are two kinds of question, and each has its own score.

**Yes/no questions**, such as "which customers will stop buying?" or "which review will be negative?", use **AUROC**:

- Each model ranks all the customers from most to least likely. AUROC measures how well the ones who really did it ended up near the top.
- **0.5 = coin flip, 1.0 = perfect.** In retail, **0.65–0.75 is typical and useful**. Higher is better.
- A gap of 0.01–0.02 is small but real. 0.05 or more is a clear difference.

**"How many" questions**, such as "how many units will this store sell next week?", use **% error**:

- The average miss as a share of actual sales. **35% means off by about a third. Lower is better.**
- Above 100% means the misses add up to more than total sales.

A few questions use other scores, explained where they appear: **average miss** for spend and sales amounts, **recommendation hit rate** and **price sensitivity**.

---

## 3. Results at a glance

![Kumo vs expert model vs rule of thumb](figures/fig_summary.png)

Each question has three bars: grey is the rule of thumb, black is the expert model and green is Kumo. In the top chart, a longer bar is better. In the bottom chart, which shows % error, a shorter bar is better. Where the green bar is as good as the black one, Kumo matched the expert model without any model building.

---

## 4. Results by dataset

### Synerise: European online retailer (RecSys Challenge 2025)
Anonymized purchase and cart logs, June–Nov 2022. We used 50,000 customers.
**Question type:** yes/no (AUROC; higher is better). Predicts behavior over the next 14 days.

| Question | Rule of thumb | Expert model | Kumo | Verdict |
|---|---|---|---|---|
| Which customers will stop buying? | 0.65 | 0.68 | **0.69** | Kumo as good as the expert model |
| Which customers will buy in key categories? | 0.62 | 0.65 | **0.66** | Kumo slightly better |

**Reading it:** all three are well above 0.5, so behavior here is predictable. Kumo topped the expert model while learning from 3,000 examples instead of 35,000–52,000. This was Kumo's best dataset.

### H&M: fashion retailer (RelBench)
Two years of purchases: 15.5M transactions, 1.4M customers, 106k products.

| Question | Type and score | Rule of thumb | Expert model | Kumo | Verdict |
|---|---|---|---|---|---|
| Which customers will stop buying next week? | Yes/no (AUROC, higher is better) | 0.50 (coin flip) | 0.68 | 0.67 | About equal |
| How much will each product sell next week? | Amount (average miss in scaled sales value, lower is better) | 0.070 | **0.034** | 0.071 | Expert model halves the error; Kumo no better than predicting zero |
| Top-12 recommendations per customer | Hit rate (MAP@12, higher is better) | 0.005 best sellers; **0.039** "re-buy what you bought" | 0.020 | 0.009 | Kumo beat best sellers but lost to the simple re-buy rule |

**Reading it:** churn is close to expert level. Product sales are hard because 83% of products sell nothing in a given week. Kumo correctly ranked which products would sell, but its amounts were too low. Recommendation scores are tiny for everyone, because only 36% of customers bought anything on the shortlist every method chose from.

### Amazon books (RelBench)
Amazon book reviews 2008–2018, with a review standing in for a purchase. 20.9M reviews. We predicted the next 3 months.

| Question | Type and score | Rule of thumb | Expert model | Kumo | Verdict |
|---|---|---|---|---|---|
| Which customers will stop? | Yes/no (AUROC, higher is better) | 0.50 (coin flip) | **0.69** | 0.64 | Expert model better |
| Which products will stop selling? | Yes/no (AUROC) | 0.50 (coin flip) | **0.82** | 0.75 | Expert model better |
| Customer spend | Amount (average miss in $, lower is better) | 15.8 | **13.2** | 14.9 | Kumo beats the rule, trails the expert model |
| Product sales value | Amount (average miss in $, lower is better) | 60.5 | **38.8** | 53.4 | Same pattern |

**Reading it:** Kumo was clearly useful, well above a coin flip and better than a flat guess. But the expert model, trained on 300,000 examples, was better on every question.

### Amazon Reviews 2023: beauty products
701k reviews of 113k beauty products, 2000–2023.

| Question | Type and score | Rule of thumb | Expert model | Kumo | Verdict |
|---|---|---|---|---|---|
| Will a new review be negative (1–2 stars)? | Yes/no (AUROC, higher is better) | 0.65 (product's past share of bad reviews) | 0.69 | 0.67 | Close |
| How many reviews will a product get in 90 days? | Amount (average miss in reviews, lower is better) | 0.37 | **0.30** | 0.37 | Kumo no better than predicting zero |

**Reading it:** Kumo adds a little over the rule for spotting negative reviews. Review counts are mostly zero (85% of products get none), which is the same weakness as H&M product sales.

### Taobao (Alibaba marketplace)
99M "item shown to a shopper" records labeled click or no-click. We sampled 40,000 shoppers.

| Question | Type and score | Rule of thumb | Expert model | Kumo | Verdict |
|---|---|---|---|---|---|
| Will the shopper click the item shown? | Yes/no (AUROC, higher is better) | 0.53 (shopper's past click rate) | **0.59** | 0.53 | Kumo no better than the rule |

**Reading it:** all scores are low. The files this dataset is designed around (shopper profiles, long browsing histories, image features) are 64 GB and were not used. Treat this as a weak test rather than a firm verdict.

### Dominick's Finer Foods: orange juice (Chicago grocery, 1989–1997)
Weekly checkout data for 12 orange juices in 86 stores: 364k store-weeks with prices and promotions.

| Question | Type and score | Rule of thumb | Expert model | Kumo | Verdict |
|---|---|---|---|---|---|
| Units per store and product next week | % error (lower is better) | 105% (8-week average) | 54% | 56% (Tabular); 61% (Relational, raw tables) | About equal |
| Units over the next 12 weeks, promotion plan known | % error | 118% | **43%** | 75% (Tabular); 131% (Forecast) | Expert model clearly better |
| What happens to sales if price rises 10%? | Price sensitivity | – | about −16% | about −18% | Kumo's answer is realistic for this product |

**Reading it:** for next week, Kumo is as accurate as the expert model and halves the rule of thumb's error. For 12 weeks ahead, the expert model handles promotion calendars better. Kumo Forecast can't use planned prices or promotions at all, which is why it scored worst. Kumo's price sensitivity lines up with what pricing research reports for orange juice.

### FreshRetailNet-50K: fresh food (2024)
Hourly sales for 50,000 store-product series, with an hourly sold-out flag. We tested on 500 series.

| Question | Type and score | Rule of thumb | Expert model | Kumo | Verdict |
|---|---|---|---|---|---|
| Daily sales for the next 7 days | % error (lower is better) | 37% (last 7-day average) | 34% | 35% (Tabular); 41% (Forecast) | About equal |
| Sales lost to empty shelves | % error (lower is better) | 62% | 60% | **56%** | **Kumo best** |

**Reading it:** next-week demand is on par with the expert model. For empty shelves, we hid evening sales on days the shelf was full and asked each model to fill them in. Kumo was the most accurate, which matters for estimating true demand and lost revenue.

---

## 5. Bottom line

| Use case | Ready today? |
|---|---|
| Customer churn and likelihood to buy | **Yes.** Matches or nearly matches an expert model with no model building. |
| Next-week demand, price sensitivity, sales lost to stockouts | **Yes,** given the same inputs a planner would use (Kumo Tabular). |
| Spend and sales amounts | **Partly.** Beats simple rules, trails expert models. Weak where most answers are zero. |
| 12-week forecasts with promotion plans | **No.** Keep the existing forecaster. |
| Product recommendations, ad clicks | **No.** Simple rules or existing systems did as well or better. |

**Practical limit:** each hosted request carries at most 30 MB, about 1,000–5,000 examples. Scoring millions of customers means many requests.

---

## 6. Where to find more

All files are in the GitHub folder [rkharwar-nv/dataset_analysis/kumo-analysis](https://github.com/rkharwar-nv/dataset_analysis/tree/main/kumo-analysis):

- `README.md`: how to read the reports.
- `REPORT_PLAIN.md`: a 5-minute plain-language version.
- `REPORT.md`: full detail on every dataset and every request sent to Kumo.
- `BASELINES.md`: every input to every expert model.
- `REPRODUCE.md`: how to re-run everything.
