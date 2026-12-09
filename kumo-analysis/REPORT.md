# NVIDIA Kumo on public retail datasets

*Generated 2026-12-09 from `results/*.json` by `scripts/make_report.py`. All numbers are on held-out data that the models never saw labels for.*

## 1. Overall summary

We ran **19 retail prediction tasks on 7 public datasets** through NVIDIA's hosted Kumo endpoints (`nvidia/kumo-relational` and `nvidia/kumo-tabular` on build.nvidia.com) and the open Kumo Forecast model, and compared every result against a tuned LightGBM model with hand-engineered features plus a simple baseline. In total we made **64 hosted prediction calls**, sent **0.91 GB** of request JSON and scored **198,733 rows**.

- **Kumo was within 10% of a tuned LightGBM on 7 of 19 tasks and ahead on 3, with no model training**; on 4 tasks it was more than 50% worse. LightGBM was trained on up to 300,000 rows with features we designed per dataset. Kumo saw 1,000–10,000 labeled examples per request: Kumo Relational read the raw tables with no feature engineering, while Kumo Tabular received the same engineered features as LightGBM.
- **Strongest fit: customer-level classification on event logs** — churn and propensity on Synerise (AUROC 0.691 and 0.664, at or above LightGBM), H&M churn (0.666 vs 0.681), and negative-review risk on Amazon 2023 (0.669 vs 0.686). These are exactly the "which customers should we act on" questions retail CRM teams ask.
- **Tabular demand with engineered lags is close to LightGBM**: Dominick's next-week units WAPE 0.563 vs 0.543, FreshRetailNet 7-day forecast 0.348 vs 0.344, and Kumo Tabular was the best model for recovering stockout-censored demand (0.561 vs 0.599).
- **Weak spots: zero-heavy regression and long-horizon promo forecasting.** On sales, LTV and review-volume targets where most entities are 0, the hosted model returns the median of its predicted distribution, which sits near 0, so MAE barely beats a constant (H&M article sales 0.071 vs median 0.070; LightGBM 0.034). For 12-week Dominick's forecasts, Kumo Tabular (0.745) and history-only Kumo Forecast (1.309) trail LightGBM (0.426), because promotions drive most of the volume.
- **Price elasticity looks economically sensible**: re-scoring held-out rows at ±10% price gives a median own-price elasticity of -1.83 for Kumo Tabular and -1.63 for LightGBM, with only 3% of rows having the wrong sign.
- **Recommendations (pairs table):** Kumo MAP@12 0.009 vs popularity 0.005, repurchase-then-popularity 0.039, LightGBM on the same pair features 0.020. Kumo beats popularity but not a simple "rebuy what you bought recently" rule: with only 1,000 labeled pairs per request (the payload cap), it does not pick up that rule as sharply.
- **Operationally**, the hosted endpoints are fast (seconds per call) but capped at 30 MB per request, one request at a time, with the context resent on every call. That limits context to roughly 1,000–5,000 labeled examples, depending on how much linked history each example pulls in.

![Scoreboard](figures/fig1_scoreboard.png)

## 2. The datasets in detail

This section explains, dataset by dataset, what the data is, which questions were asked, what was used or left out (and whether that applied to Kumo, LightGBM or both), and exactly what each model was given. The table below is the overview; the subsections that follow give the detail. How each LightGBM model was built is documented in `BASELINES.md`.

**At a glance: full dataset vs what was used**

| Dataset | Full source | Subset used here |
|---|---|---|
| RelBench rel-hm (H&M) | transactions 15,453,651 rows, article 105,542 rows, customer 1,371,980 rows | all tables as context graph; 10,000 of 74,575 test rows scored; columns dropped: colour_group_name, department_name, garment_group_name, graphical_appearance_name, index_group_name, index_name, perceived_colour_master_name, perceived_colour_value_name, product_code, product_type_name, section_name |
| RelBench rel-amazon | review 20,862,040 rows, product 506,012 rows, customer 1,850,193 rows | all tables as context graph; 10,000 of 351,885 test rows scored; columns dropped: review_text, summary, brand, category, description, title, customer_name |
| Amazon Reviews 2023 | 571M reviews across 33 categories; All_Beauty: 701,528 reviews, 112,590 products, 631,986 users | All_Beauty in full; 3,000 labeled examples, 10,000 scored rows per task |
| Synerise RecSys 2025 | 1,000,000 relevant clients; product_buy 1,775,394, add_to_cart 5,674,064, remove_from_cart 1,937,170, page_visit 156,032,014, search_query 10,218,831; 1,260,365 products | 50,000 sampled clients: product_buy 64,777, add_to_cart 138,881, remove_from_cart 61,877 (page visits, search queries left out) |
| Taobao-MM | 76,015,123 train + 22,979,465 test impressions, 8.79M users, 35.4M items (139 GB incl. behaviour sequences and embeddings) | 40,000 test users: 447,761 impressions, 14,152,431 history rows, 296,076 items |
| Dominick's (refrigerated orange juice file) | 3,048,741 store-UPC-weeks, 93 stores, 227 UPCs, weeks 1–399 (1989–1997) | 363,931 rows: 12 OJ UPCs × 86 stores (1,032 series) |
| FreshRetailNet-50K | 4,500,000 store-product-days (50,000 series × 90 days, 24 hourly values each) + 7-day eval | 500 test series, 4,000 series for labeled examples |

### How to read each dataset section

Every dataset below is described the same way:

- **What it is**: where the data comes from and what one row means, with a few real rows.
- **Questions asked**: what was predicted, and the time periods. Models learn only from the earlier period and are scored on the later period; the answers for the later period were hidden from every model.
- **What we used**: how much of the dataset was used, what was sampled and why.
- **Columns left out**: for every column that was not used, why it was left out and whether that applied to **Kumo**, **LightGBM** or both.
- **What Kumo was given**: which Kumo model, what one request contained, and how many requests were made.
- **What LightGBM was given**: how the "expert team" model we built was trained. Full input lists are in `BASELINES.md`.

Two terms used throughout:

- **Labeled example**: a past case with a known answer, for example "customer 155 on 7 Sep 2020, did not buy in the next week". Kumo receives a few thousand of these *inside each request* and learns the pattern on the spot. LightGBM is *trained* on many more of them in advance.
- **Linked rows**: for each customer or product in a Kumo Relational request, the client software on our machine also attaches related rows from the other tables, such as that customer's recent purchases and the products they bought. Only rows dated **before** the prediction date are attached. Kumo Tabular gets one flat row per example instead.

---

### 2.1 H&M fashion retailer (RelBench `rel-hm`)

**What it is.** Two years of H&M online purchases (Sept 2018 – Sept 2020), released by H&M on Kaggle and packaged by Stanford's RelBench benchmark. Prices are scaled, not real currency.

| Table | Rows | One row is | Main columns |
|---|---|---|---|
| `transactions` | 15,453,651 | one item bought | date, customer, article, price, sales channel (online/store) |
| `customer` | 1,371,980 | one customer | age, club-member status, fashion-newsletter frequency, two flags, postal code (scrambled) |
| `article` | 105,542 | one product variant | product type, product group, colour, department, section, garment group (each as a code and a name), product name, free-text description |

Sample rows from `transactions`:

| t_dat | customer_id | article_id | price | sales_channel_id |
|---|---|---|---|---|
| 2019-09-07 | 155 | 51985 | 0.0102 | 1 |
| 2019-09-07 | 155 | 83127 | 0.0424 | 1 |

**Questions asked** (prediction date 14 Sept 2020):

1. **Customer churn**: will a customer who has bought before make **no** purchase in the next 7 days? There are 74,575 eligible customers; we scored a random 10,000.
2. **Article sales**: total sales value of each article in the next 7 days. There are 105,542 articles; we scored a random 10,000. 83% of articles sell nothing in that week.
3. **Recommendations**: the 12 articles each of 200 customers is most likely to buy next week (details below).

**What we used.** All three tables in full, as the graph Kumo can draw linked rows from. Only the number of customers and articles *scored* was sampled (10,000), to keep the number of hosted requests manageable.

**Columns left out**

| Column(s) | Why | Kumo | LightGBM |
|---|---|---|---|
| 11 article name columns (`colour_group_name`, `department_name`, `product_type_name`...) | Each repeats a numeric code column; NVIDIA's client leaves them out of its standard RelBench setup | Left out (got the codes instead) | **Used** for article sales (codes and names); article details not used for customer churn |
| `prod_name`, `detail_desc` | Free text; Kumo Relational does not read free text | Left out | Left out (too many distinct values) |
| `postal_code` | Scrambled code with hundreds of thousands of values | Left out (text) | Left out |

**What Kumo was given.** Kumo Relational on build.nvidia.com.

- **Labeled examples:** the most recent customers or articles with a known outcome (as of 7 Sept 2020). We tried 1,000, 2,500 and 5,000.
- **Linked rows:** for churn with 5,000 examples, the first request carried 191,492 linked purchase rows and 165,985 article rows.
- **Request size:** up to 30.7 MB, just under the 30 MB cap, so the 10,000 customers to score were split into batches. That took 5 requests, each resending the examples.

**What LightGBM was given.** 300,000 labeled examples from 8 weekly dates (20 July – 7 Sept 2020), with hand-built inputs: purchases and spend over 7/30/90/365 days, recency, tenure and customer profile. For article sales, it also got the article codes and names.

**Recommendations, specifically.** The hosted Kumo cannot rank all 105,542 articles directly, so for each of 200 customers we built a shortlist of about 112 candidates: their own recent articles plus the 100 best sellers of the previous week. Kumo then scored each customer-article pair as "will buy / won't buy". It received 1,000 labeled pairs from the week before (25% purchases). LightGBM was trained on 67,644 such pairs using 4 inputs: times bought before, days since last bought, best-seller rank and units sold last week. Only 36% of customers bought anything that was on their shortlist, which caps every method.

**Results.**

- **Churn:** Kumo 0.67 vs LightGBM 0.68 (the published research model scored 0.70).
- **Article sales:** Kumo ranked which articles would sell well, but its amounts were no better than predicting 0, while LightGBM halved the error.
- **Recommendations:** Kumo beat "best sellers" but lost to "re-buy what you bought recently".

---

### 2.2 Amazon book reviews (RelBench `rel-amazon`)

**What it is.** Amazon customer reviews of books, 2008–2018, packaged by RelBench. A review is used as a stand-in for a purchase.

| Table | Rows | One row is | Main columns |
|---|---|---|---|
| `review` | 20,862,040 | one review | date, customer, product, star rating, verified-purchase flag, review text, summary |
| `product` | 506,012 | one book | price, brand/author page, category list, title, description |
| `customer` | 1,850,193 | one reviewer | name |

Sample rows from `review` (text columns not shown):

| review_time | customer_id | product_id | rating | verified |
|---|---|---|---|---|
| 2008-01-01 | 193 | 87 | 2.0 | False |
| 2008-01-01 | 5669 | 33 | 5.0 | False |

**Questions asked** (prediction date 1 Jan 2016, looking 3 months ahead):

1. **Customer churn**: will an active customer write no reviews? 351,885 eligible.
2. **Customer spend**: total price of the books a customer reviews. Same customers.
3. **Product churn**: will a product receive no reviews? 166,842 eligible.
4. **Product sales value**: total price of the reviews a product receives. 178,334 eligible.

For each question we scored a random 10,000.

**What we used.** All 20.9 million reviews as the graph. Only the scored entities were sampled.

**Columns left out**

| Column(s) | Why | Kumo | LightGBM |
|---|---|---|---|
| `review_text`, `summary`, product `title`, `description` | Free text | Left out | Left out |
| product `brand` (author page names) | Text with very many values | Left out | Left out |
| product `category` | A list of categories per product; the hosted Kumo rejects list-valued columns (this caused an error until removed) | Left out | Left out |
| `customer_name` | Personal name, no predictive use | Left out | Left out |

So Kumo saw review dates, star ratings, the verified flag and book prices. LightGBM saw the same facts summarized (except the verified flag).

**What Kumo was given.** Kumo Relational on build.nvidia.com.

- **Labeled examples:** 5,000 per request, all dated 1 Oct 2015.
- **Linked rows:** customer questions carried about 107,000 review rows and 106,000 product rows per request. Product questions carried about 230,000 review rows and 230,000 customer rows.
- **Request size:** 3 requests per question, 10.7–21.3 MB each.

**What LightGBM was given.** 300,000 labeled examples from 8 quarterly dates (Jan 2014 – Oct 2015). Inputs: review count, star ratings and prices over 7/30/90/365 days, recency and tenure, plus price for the product questions.

**Results.**

- **Churn:** Kumo 0.64 vs 0.69 for customers, and 0.75 vs 0.82 for products.
- **Spend and sales value:** Kumo beat a flat guess but trailed LightGBM.

---

### 2.3 Amazon Reviews 2023, beauty products

**What it is.** The 2023 release of Amazon reviews from UC San Diego's McAuley Lab: 571 million reviews across 33 categories. We used one category, **All_Beauty**: 701,528 reviews of 112,590 products by 631,986 users, 2000–2023.

We rebuilt it into three tables:

| Table | Rows | One row is | Columns |
|---|---|---|---|
| `product` | 112,565 | one product | price, brand/store (top 300, rest "other"), number of listed features, description length, title length |
| `review_event` | 701,528 | someone reviewed a product | product, date, verified purchase |
| `review_rating` | 701,528 | the star rating of that review | product, stars, "known from" date (one day after the review) |

Splitting the review from its rating means that when Kumo predicts a review's rating, that review's own stars are never visible to it.

Sample review rows:

| parent_asin | date | rating | verified |
|---|---|---|---|
| B000050FDE | 2000-11-01 | 5 | False |
| B000050FDE | 2001-01-16 | 2 | False |

**Questions asked**

1. **Product review volume:** how many reviews a product gets in the next 90 days. Prediction date 1 Jan 2022, among 36,743 products reviewed in the prior year; we scored 10,000. 85% get none. Labeled examples came from 1 July and 1 Oct 2021.
2. **Negative review risk:** will a new review be 1–2 stars? Examples come from 2021 reviews; we scored 10,000 of the 75,986 reviews written from Jan 2022 to Sept 2023. 25% are negative.

Customer-level questions were not asked, because users write only 1.1 reviews on average.

**Columns left out**

| Column(s) | Why | Kumo | LightGBM |
|---|---|---|---|
| Review text, title, images | Free text / images | Left out | Left out |
| `helpful_vote`, product `average_rating`, `rating_number` | Measured when the data was collected in 2023, so they would reveal the future | Left out | Left out |
| Product category lists and detail fields | Lists / long text | Left out | Left out |
| `user_id` | Almost every user appears once, so there is no history to learn from | Left out | Left out |

**What Kumo was given.** Kumo Relational on build.nvidia.com.

- **Labeled examples:** 3,000 per request.
- **Linked rows:** up to 48 linked reviews per product.
- **Request size:** 4 requests per question, 5.7 MB (volume) and 14.6 MB (negative reviews).

**What LightGBM was given.** 75,747 products (volume) and 100,000 reviews (negative), with inputs such as review counts and negative share over 30/90/365 days, average stars, recency, price and brand.

**Results.**

- **Negative reviews:** Kumo 0.67 vs LightGBM 0.69, vs 0.65 for "the product's past share of bad reviews".
- **Review volume:** Kumo was no better than predicting 0.

---

### 2.4 Synerise online retailer (RecSys Challenge 2025)

**What it is.** Anonymized behavior logs of a real online retailer, released by Synerise for the 2025 ACM RecSys Challenge. It covers 23 June – 9 Nov 2022, with the challenge's official answers for 10–23 Nov 2022. Product names and search queries are scrambled into number codes; prices are given as bands from 0 to 99.

| Table | Rows (full) | One row is |
|---|---|---|
| `product_buy` | 1,775,394 | a purchase: customer, time, product |
| `add_to_cart` | 5,674,064 | an add-to-cart |
| `remove_from_cart` | 1,937,170 | a remove-from-cart |
| `page_visit` | 156,032,014 | a page view (URL code) |
| `search_query` | 10,218,831 | a search (scrambled query) |
| `product_properties` | 1,260,365 | a product: category, price band, scrambled name |

Sample `product_buy` rows:

| client_id | timestamp | sku |
|---|---|---|
| 13068810 | 2022-06-23 00:18:55 | 288797 |
| 22269508 | 2022-06-23 00:22:35 | 1051863 |

**Questions asked** (prediction date 10 Nov 2022; answers from the official challenge file):

1. **Buyer churn:** will a customer who bought in the last 90 days buy **nothing** in the next 14 days? 17,924 eligible in our sample; we scored 10,000. 89% don't buy.
2. **Category propensity:** will a recently active customer buy in any of the challenge's 100 target categories in the next 14 days? 26,600 eligible; we scored 10,000. Only 3.9% do.

**What we used.** A random 50,000 of the challenge's 1,000,000 "relevant" customers, with all their purchase and cart events (64,777 purchases, 138,881 adds, 61,877 removes) and the 89,287 products they touched.

**Columns left out**

| Data | Why | Kumo | LightGBM |
|---|---|---|---|
| `page_visit` (156M rows) | Very large; URLs are codes with no meaning; would dominate the 30 MB request | Left out | Left out |
| `search_query` | Queries are scrambled number vectors, not words | Left out | Left out |
| Product `name` | Scrambled number vector | Left out | Left out |
| The other 950,000 customers | Sampling to keep processing on this machine fast | Left out | Left out |

**What Kumo was given.** Kumo Relational on build.nvidia.com.

- **Labeled examples:** 3,000 customers as of 27 Oct 2022, labeled from what they did 27 Oct – 9 Nov.
- **Linked rows:** up to 32 of each kind of event per customer, plus the products involved, for example about 15,700 purchase rows and 22,200 add-to-cart rows per request.
- **Request size:** 4 requests of about 4 MB.

**What LightGBM was given.** 35,005 (churn) and 51,867 (propensity) examples from 13 and 27 Oct, with purchase counts, price bands, recency and cart activity over 7/30/90 days. A second LightGBM trained on only 3,000 examples was also tested.

**Results.**

- **Churn:** Kumo 0.69 vs LightGBM 0.68.
- **Category propensity:** Kumo 0.66 vs 0.65.

This was Kumo's best dataset.

---

### 2.5 Taobao-MM (Alibaba)

**What it is.** A 2025 research dataset from Alibaba's Taobao marketplace: 99 million "an item was shown to a user" records, each labeled click or no-click, from 8.79 million users and 35.4 million items. Every ID is scrambled. The full release is 139 GB, including each user's last 1,000 interactions and image/text embeddings for items.

| Table | Rows | One row is | Columns |
|---|---|---|---|
| `train_samples` | 76,015,123 | an item shown to a user (earlier period) | user, item, clicked? |
| `test_samples` | 22,979,465 | the same, later period | user, item, clicked? |
| `item_features` | 4,164,497 | an item | category, city, province (all codes) |

Sample impression rows:

| user | item | click |
|---|---|---|
| 5270335496557058538 | 8759000550008295515 | 0 |
| -7199436471389686639 | -694357089949982334 | 0 |

**Question asked.** **Click propensity:** for an item shown in the later period, will the user click it? 13.8% do.

**What we used.**

- **Users:** 40,000 random test-period users. 30,000 supply the labeled examples and 10,000 others are scored, so no scored user's answers are ever in the data.
- **Impressions:** their 447,761 later-period impressions.
- **History:** 14.2 million earlier-period impressions. That is all of the sampled users' history, plus up to 100 other users' impressions of each item, so item popularity is visible.
- **Items:** 296,076.

**Columns left out**

| Data | Why | Kumo | LightGBM |
|---|---|---|---|
| User profile files (age, gender, city) and each user's last-1,000-item behavior sequence | 64 GB, not downloaded | Left out | Left out |
| Item image/text embeddings | Not downloaded | Left out | Left out |

The methods published with this dataset are built around exactly these files, which is a major reason all scores here are low.

**What Kumo was given.** Kumo Relational on build.nvidia.com.

- **Labeled examples:** 3,000 impressions per request.
- **Linked rows:** each impression's user and item, then up to 32 earlier impressions of that user and of that item, for about 171,000 history rows per request.
- **Request size:** 4 requests of 15.6 MB.

**What LightGBM was given.** 335,714 impressions of the 30,000 example users, with inputs such as the user's past click rate, the item's past click rate, category click rate, the user's click rate in that category, and item category and location.

**Results.** Kumo 0.53, the same as "user's own past click rate"; LightGBM 0.59.

---

### 2.6 Dominick's Finer Foods: orange juice (Kilts Center, Chicago Booth)

**What it is.** Weekly checkout-scanner data from 93 Dominick's grocery stores in Chicago, 1989–1997, published by the University of Chicago's Kilts Center. It's one of the most studied datasets for pricing research. We used the **refrigerated orange juice** file.

| Table | Rows | One row is | Main columns |
|---|---|---|---|
| Movement file `wrfj` | 3,048,741 | one product in one store in one week | store, UPC (product), week, units sold, price, pack quantity, promotion code (bonus buy / coupon / price reduction), profit, data-quality flag |
| Product list `upcrfj` | 228 | one product | description, size |
| Store demographics `demo` | 107 | one store | 510 neighborhood statistics (income, education, ethnicity, age, density...) |

Sample movement rows:

| STORE | UPC | WEEK | MOVE (units) | PRICE | SALE (promo) |
|---|---|---|---|---|---|
| 2 | 1110000142 | 1 | 64 | 2.29 | – |
| 2 | 1110000142 | 3 | 9 | 2.29 | B (bonus buy) |

**What we used.** 363,931 rows: the **12 best-selling orange juices** across Tropicana, Minute Maid, Dominick's own brand and Tree Fresh, in the **86 stores** that have demographics, with valid data (quality flag OK, price above 0). That gives 1,032 store-product series. Models learn from weeks 248–347 and are tested on weeks 348–399 (1996–1997). Earlier weeks were used only to calculate past-sales inputs.

**Questions asked**

1. **Next-week units** per store and product, with that week's price and promotion known. We scored 8,000 store-weeks.
2. **Price sensitivity:** how units change if the price is 10% higher or lower, from 1,500 store-weeks re-scored at 0.9×, 1.0× and 1.1× the price.
3. **12-week forecast** from week 347 for 200 store-product series, with the planned prices and promotions known (2,185 store-weeks).

**Data left out**

| Data | Why | Kumo | LightGBM |
|---|---|---|---|
| 215 other juice products (low sellers, plus fruit punch and Sunny Delight) | Focus on the core orange-juice products that drive the category | Left out | Left out |
| 7 stores without demographics; rows failing the quality flag | Data quality | Left out | Left out |
| `PROFIT` column | It's the retailer's margin, which isn't known in advance for planning | Left out | Left out |
| 504 of 510 demographic columns | Kept 6 standard ones: income, education, ethnicity, household size, share over 60, density | Left out | Left out |

We **added** calculated columns that both Kumo Tabular and LightGBM received:
- price per ounce, and price relative to the product's usual price;
- the cheapest juice price in the store that week, and how many juices were on promotion;
- units sold 1, 2 and 4 weeks ago, and the 8- and 26-week averages.

**What Kumo was given.** Three different Kumo setups:

- **Kumo Tabular** (hosted): one flat table with 24 columns and 10,000 labeled store-weeks, in a single request of about 3.7 MB.
- **Kumo Relational** (hosted), working from **raw** tables with no calculated columns: stores, products, store-product series, weekly offers (price and promotion) and weekly sales. Each week's sales only become visible 6 days later, so a week's own sales are never seen. It received 1,500 labeled examples and up to 32 linked weeks each, over 4 requests of about 24 MB.
- **Kumo Forecast** (run locally): only each series' own weekly sales history (and price history), up to week 347.

**What LightGBM was given.** 96,829 store-weeks from weeks 248–347, with the same 24 columns as Kumo Tabular.

**Results.**

- **Next week:** Kumo Tabular was off by 56% vs LightGBM's 54%; Kumo Relational, from raw tables, was off by 61%.
- **Price sensitivity:** a 10% price rise means about 18% fewer units (Kumo), in the range usually reported for this product category.
- **12 weeks ahead:** LightGBM was clearly better.

---

### 2.7 FreshRetailNet-50K (fresh food)

**What it is.** A 2025 public dataset of fresh-food sales: **50,000 store-product series** with 90 days of **hourly** sales (28 Mar – 25 Jun 2024) and an **hourly in-stock / sold-out flag**, plus discounts, holidays, promotions and weather. There's an official 7-day evaluation week (26 Jun – 2 Jul). Sales are in scaled units, and about a quarter of all hours are sold out. That makes it unusual: you can see when demand was cut off by an empty shelf.

| Table | Rows | One row is | Columns |
|---|---|---|---|
| `train` | 4,500,000 | one product in one store on one day | city, store, store group, category (3 levels), product, date, daily sales, 24 hourly sales, 24 hourly sold-out flags, number of sold-out hours, discount, holiday, promotion, rain, temperature, humidity, wind |
| `eval` | 350,000 | the same, for the 7 evaluation days | same columns |

Sample row (shortened):

| store | product | date | daily sales | hourly sales | sold-out hours | discount | temp °C |
|---|---|---|---|---|---|---|---|
| 0 | 38 | 2024-03-28 | 0.1 | 0,0,…,0.1,…,0 | 0 | 1.0 (no discount) | 15.5 |

**What we used.** A random **500 series to test** and **4,000 other series** to supply labeled examples and LightGBM training data (seed 0). No columns were removed. For daily forecasting, hourly values were summarized into daily inputs.

| Data | Why | Kumo | LightGBM |
|---|---|---|---|
| The other 45,500 series | Sampling; Kumo Forecast takes about 2.5 seconds per series on this CPU-only machine | Left out | Left out |

**Questions asked**

1. **7-day forecast:** daily sales for each of the 500 test series over the official evaluation week (3,500 store-days).
2. **Sales lost to empty shelves.** Real lost sales can never be seen, so we tested on days the shelf was full all day. We hid the evening hours (1,989 days, 10,072 hours) and asked each model to estimate them, then compared against the real figures. We then applied the models to 2,000 real sold-out days.

**What Kumo was given.**

- **Kumo Tabular** (hosted): 10,000 labeled rows per request, about 2.4 MB, in 1–2 requests. The 30 forecasting columns included past 7 days of sales, averages, sold-out hours, discount, holiday and weather; the shelf-recovery task used 22 columns.
- **Kumo Forecast** (run locally): each series' last 21 days of hourly sales (512 hours), with and without the hourly sold-out history.

**What LightGBM was given.** The same columns as Kumo Tabular, trained on 140,000 store-days (forecast) and 59,583 hidden hours (shelf recovery).

**Results.**

- **7-day forecast:** Kumo Tabular was off by 35% vs LightGBM's 34%; Kumo Forecast, with history only, by 41%.
- **Shelf recovery:** Kumo Tabular was the best of all methods (56% vs 60%).
- **Real sold-out days:** the models disagree a lot on how much was lost, from 46% to 126% of observed sales. This can't be checked.

---

### 2.8 All results at a glance

**Relational and behavioral datasets**

| Dataset | Use case | Metric | Kumo | LightGBM | Simple baseline | Kumo vs LightGBM |
|---|---|---|---|---|---|---|
| RelBench rel-hm (H&M) | Customer churn, 7 days | AUROC ↑ | **0.666** | 0.681 | 0.500 (random (0.5)) | -8% |
| RelBench rel-hm (H&M) | Article sales, 7 days | MAE ↓ | **0.071** | 0.034 | 0.070 (Global median (train)) | -53% |
| RelBench rel-hm (H&M) | Top-12 recommendations | MAP@12 ↑ | **0.009** | 0.020 | 0.005 (Popularity, last 7 days) | -56% |
| RelBench rel-amazon | Customer churn, 3 months | AUROC ↑ | **0.640** | 0.690 | 0.500 (random (0.5)) | -26% |
| RelBench rel-amazon | Customer LTV, 3 months | MAE ↓ | **14.862** | 13.182 | 15.753 (Global median (train)) | -11% |
| RelBench rel-amazon | Product churn, 3 months | AUROC ↑ | **0.752** | 0.820 | 0.500 (random (0.5)) | -21% |
| RelBench rel-amazon | Product LTV, 3 months | MAE ↓ | **53.364** | 38.774 | 60.471 (Global median (train)) | -27% |
| Amazon Reviews 2023 (All_Beauty) | Product review volume, 90 days | MAE ↓ | **0.371** | 0.304 | 0.368 (Global median (train)) | -18% |
| Amazon Reviews 2023 (All_Beauty) | Negative-review risk | AUROC ↑ | **0.669** | 0.686 | 0.653 (Product's past negative share) | -9% |
| Synerise RecSys 2025 | Buyer churn, 14 days | AUROC ↑ | **0.691** | 0.683 | 0.647 (Recency only (days since last buy)) | +4% |
| Synerise RecSys 2025 | Category propensity, 14 days | AUROC ↑ | **0.664** | 0.654 | 0.618 (Recency only (days since last buy)) | +6% |
| Taobao-MM | Click propensity | AUROC ↑ | **0.529** | 0.591 | 0.529 (User's past CTR) | -68% |

![AUROC](figures/fig2_auroc.png)

**Demand and pricing datasets**

| Dataset | Use case | Metric | Kumo | LightGBM | Simple baseline | Kumo vs LightGBM |
|---|---|---|---|---|---|---|
| Dominick's (orange juice) | Next-week units at posted price | WAPE ↓ | **0.563** | 0.543 | 1.051 (Mean of last 8 weeks) | -4% |
| Dominick's (orange juice) | Next-week units, raw tables | WAPE ↓ | **0.613** | 0.543 | 1.051 (Mean of last 8 weeks) | -11% |
| Dominick's (orange juice) | 12-week forecast, promo plan known | WAPE ↓ | **0.745** | 0.426 | 1.182 (Mean of last 8 weeks at origin) | -43% |
| Dominick's (orange juice) | 12-week forecast, history only | WAPE ↓ | **1.309** | 0.426 | 1.182 (Mean of last 8 weeks at origin) | -67% |
| FreshRetailNet-50K | 7-day daily forecast | WAPE ↓ | **0.348** | 0.344 | 0.374 (Mean of last 7 days) | -1% |
| FreshRetailNet-50K | 7-day forecast, hourly history only | WAPE ↓ | **0.411** | 0.344 | 0.374 (Mean of last 7 days) | -16% |
| FreshRetailNet-50K | Stockout-censored demand recovery | WAPE (masked block) ↓ | **0.561** | 0.599 | 0.624 (Hourly-profile scaling) | +7% |

![Demand](figures/fig5_demand.png)

![Elasticity](figures/fig6_elasticity.png)

Price sensitivity was measured by re-scoring 1,500 held-out store-weeks at 0.9×, 1.0× and 1.1× the posted price. The classic log-log economics model gives about −5.5, which is inflated because promotions coincide with deep price cuts; the Kumo and LightGBM estimates (about −1.6 to −1.8) are in the more plausible range.

![Recommendations](figures/fig7_recs.png)

## 3. What this means for retail customers

- **Start with customer-level churn, win-back and propensity.** On event logs (orders, carts, visits), Kumo Relational matched or beat a tuned gradient-boosting model with no feature pipeline, training job or model registry. A retailer can point it at existing order and cart tables, supply a few thousand labeled examples from last month, and score this month's customers in minutes.
- **Use it as a fast baseline and a feature-engineering check.** Where a mature LightGBM pipeline already exists, it was usually a few AUROC points ahead. Kumo is most valuable for the long tail of questions no team has built features for, such as new categories, new regions or one-off campaigns, and for validating that a hand-built model is not missing signal.
- **Demand planning: good for short-horizon what-if questions, not yet a replacement for the promo-aware forecaster.** Kumo Tabular gave sensible price elasticities and the best stockout-corrected demand estimates, which are useful for markdown, price-test and replenishment questions. For multi-week forecasts driven by a promo calendar, keep the supervised model, or feed the planned promotions to Kumo Tabular as features (Kumo Forecast ignores future covariates).
- **Recommendations: keep candidate generation and business rules, use Kumo as a re-ranker only after testing it.** Because the hosted model scores one customer-article pair per row, ranking needs a candidate list, and a plain repurchase rule beat it on H&M fashion data. Kumo does better on "will this customer buy in this category" propensity questions than on exact-item ranking.
- **Avoid the median trap on zero-heavy targets.** For revenue, LTV or units where most customers or items are 0, the hosted endpoint returns a median that is near 0. Rank by Kumo's score and calibrate amounts separately, or reframe the question as "will they buy / sell" (classification), where Kumo did well.
- **Plan for the payload cap.** Each call can carry about 30 MB. Larger graphs fit if you cap neighbor fan-out (we used 16–48 linked rows per hop), keep text out (Kumo Relational ignores free-text columns), and batch the rows you score. The hosted service handles one request at a time per key, so nightly scoring of millions of customers needs either batching over hours or a self-hosted NIM.
- **Data readiness matters more than model choice.** Clean keys, timestamps, and categorical columns typed as categorical (not text) were the difference between a working and a silently degraded request.

## 4. How Kumo was used

Kumo models are **foundation models that learn in context**: each request carries labeled examples and the rows to score, and the model infers the pattern at prediction time. Nothing is trained or stored server-side, and the 'context window' is the set of labeled examples plus the linked rows sampled around each of them.

```mermaid
flowchart LR
  A[Your tables: customers, orders, products, events] --> B[sdm_client on our machine:<br/>time-correct graph sampling,<br/>k neighbors per hop]
  L[Labeled examples:<br/>entity, anchor time, target] --> B
  Q[Rows to score:<br/>entity, anchor time] --> B
  B -->|JSON request up to 30 MB:<br/>context subgraphs + query subgraphs| C[build.nvidia.com<br/>nvidia/kumo-relational]
  C -->|probability or quantiles per row| D[Predictions]
  F[Flat feature table<br/>up to 10k labeled rows] -->|JSON request| E[build.nvidia.com<br/>nvidia/kumo-tabular] --> D
  H[Series history<br/>512 steps] --> G[Kumo Forecast<br/>local CPU, open weights] --> D
```

| Model | Where it ran | Endpoint | Context window used here | Used for |
|---|---|---|---|---|
| **Kumo Relational** (release 1.0.0, about 31M parameters) | NVIDIA-hosted NIM | `https://ai.api.nvidia.com/v1/structured-data/nvidia/kumo-relational/predictions` | 1,000–5,000 labeled entities per request, each with a time-correct sampled subgraph (2 hops; capped at 16–48 neighbors per hop where needed); query rows batched 2,000–8,000 per call with the context resent each time | churn, LTV, sales, propensity, negative reviews, clicks, recommendations (pairs table), Dominick's on raw tables |
| **Kumo Tabular** | NVIDIA-hosted NIM | `https://ai.api.nvidia.com/v1/structured-data/nvidia/kumo-tabular/predictions` | 10,000 labeled rows × 20–30 engineered columns (one flat table, no joins) | Dominick's demand/elasticity/12-week, FreshRetailNet forecast and censored demand |
| **Kumo Forecast** | Locally on CPU with the open weights (not offered on build.nvidia.com) | none | 512 past steps per series (NaN left-padding for shorter histories), predicting 168 hours (FreshRetailNet) or 12 weeks (Dominick's); one series per call, about 0.7–2.4 s per series on 4 CPU threads | history-only forecasts |

**Why these context sizes?** The hosted relational endpoint rejects requests over 31,457,280 bytes. A labeled H&M customer brings about 20 transactions and articles with it, so 5,000 examples plus 4,000 query rows is about 25 MB. Our client halves the query batch automatically on a 413 error. More context did not help on H&M churn (1,000, 2,500 and 5,000 examples all scored 0.66–0.67), which suggests the model saturates early on this task.

![Context size](figures/fig4_context_size.png)

### Data sent with each prediction call

Totals: 64 calls, 0.91 GB, 198,733 rows scored. 'Linked-table rows' counts the rows of related tables that the client sampled and shipped with the first call, for both the labeled context and the query batch.

| Result file | Model / variant | Endpoint | Labeled examples in context | Rows scored | Calls | Largest call | Linked-table rows in first call (context + query) |
|---|---|---|---|---|---|---|---|
| ar23_negative | Kumo Relational (ctx=3000) | kumo-relational | 3,000 | 10,000 | 4 | 14.6 MB | product 6,000, review_event 110,095, review_rating 104,935 |
| ar23_volume | Kumo Relational (ctx=3000) | kumo-relational | 3,000 | 10,000 | 4 | 5.7 MB | product 6,000, review_event 39,597, review_rating 39,559 |
| dominicks_demand | Kumo Tabular (10k context rows) | kumo-tabular | 10,000 | 8,000 | 1 | 3.7 MB | 24 feature columns, flat table |
| dominicks_elasticity | Kumo Tabular | kumo-tabular | 10,000 | 4,500 | 1 | 3.0 MB | 24 feature columns, flat table |
| dominicks_horizon | Kumo Tabular (planned price/promo known) | kumo-tabular | 10,000 | 2,185 | 1 | 2.4 MB | 23 feature columns, flat table |
| dominicks_relational | Kumo Relational (raw tables, 1.5k context) | kumo-relational | 1,500 | 8,000 | 4 | 23.8 MB | store 3,500, product 3,500, series 3,500, offer 112,000, sales 112,000 |
| fresh_censor | Kumo Tabular | kumo-tabular | 10,000 | 10,072 | 2 | 2.4 MB | 22 feature columns, flat table |
| fresh_forecast | Kumo Tabular (10k context rows) | kumo-tabular | 10,000 | 3,500 | 1 | 2.4 MB | 30 feature columns, flat table |
| relbench_rel-amazon_item-churn | Kumo Relational (ctx=5000) | kumo-relational | 5,000 | 10,000 | 3 | 21.3 MB | review 230,475, product 9,000, customer 229,525 |
| relbench_rel-amazon_item-ltv | Kumo Relational (ctx=5000) | kumo-relational | 5,000 | 10,000 | 3 | 21.2 MB | review 228,652, product 9,000, customer 227,769 |
| relbench_rel-amazon_user-churn | Kumo Relational (ctx=5000) | kumo-relational | 5,000 | 10,000 | 3 | 10.7 MB | review 106,883, product 106,421, customer 9,000 |
| relbench_rel-amazon_user-ltv | Kumo Relational (ctx=5000) | kumo-relational | 5,000 | 10,000 | 3 | 10.7 MB | review 106,883, product 106,421, customer 9,000 |
| relbench_rel-hm_item-sales | Kumo Relational (ctx=1000) | kumo-relational | 1,000 | 10,000 | 2 | 16.3 MB | transactions 113,381, article 9,000, customer 105,036 |
| relbench_rel-hm_item-sales | Kumo Relational (ctx=5000) | kumo-relational | 5,000 | 10,000 | 3 | 19.9 MB | transactions 137,284, article 9,000, customer 125,701 |
| relbench_rel-hm_user-churn | Kumo Relational (ctx=1000) | kumo-relational | 1,000 | 10,000 | 2 | 29.4 MB | transactions 181,736, article 160,060, customer 9,000 |
| relbench_rel-hm_user-churn | Kumo Relational (ctx=2500) | kumo-relational | 2,500 | 10,000 | 4 | 25.5 MB | transactions 160,210, article 138,784, customer 5,750 |
| relbench_rel-hm_user-churn | Kumo Relational (ctx=5000) | kumo-relational | 5,000 | 10,000 | 5 | 30.7 MB | transactions 191,492, article 165,985, customer 7,000 |
| relhm_recs | Kumo Relational (pairs table) | kumo-relational | 1,000 | 22,476 | 6 | 20.0 MB | pair 81,142, customer 5,000, article 5,000, transactions 114,578 |
| synerise_churn | Kumo Relational (ctx=3000) | kumo-relational | 3,000 | 10,000 | 4 | 4.2 MB | client 6,000, product 22,199, product_buy 15,708, add_to_cart 22,233, remove_from_cart 10,286 |
| synerise_propensity | Kumo Relational (ctx=3000) | kumo-relational | 3,000 | 10,000 | 4 | 3.8 MB | client 6,000, product 21,575, product_buy 11,359, add_to_cart 22,495, remove_from_cart 10,846 |
| taobao_click | Kumo Relational (ctx=3000) | kumo-relational | 3,000 | 10,000 | 4 | 15.6 MB | impression 135,973, user 6,000, item 6,000, history 171,356 |

![Payload](figures/fig3_payload.png)

## 5. Method details

- **No leakage by construction.** Every relational table has a time column, and the client only samples rows before each example's anchor time. Where a row's own value would otherwise be visible (Dominick's weekly sales, Amazon ratings), it is published with a `known_at` delay. Context examples are always from an earlier period than the scored rows, and for Taobao they come from a disjoint user group.
- **Baselines.** LightGBM uses time-correct RFM-style aggregates (counts, sums and means over 7/30/90/365 days, recency, tenure) plus entity attributes, trained on up to 300k rows from several earlier anchor dates. Regression uses an L1 objective. Simple baselines are a constant median, recency, persistence, the past click rate, or seasonal naive. On Synerise and Taobao we also trained LightGBM on the same 3,000 rows that Kumo saw. The full input list, training data and settings of every LightGBM model are documented in `BASELINES.md`.
- **Sampling.** 10,000 held-out rows per task (seed 0), with 95% bootstrap intervals in `results/*.json`. RelBench numbers are on a 10k sample of the official test split, so compare published full-test numbers with care.
- **Hosted-endpoint behavior we observed:** `inference_config` overrides (ensembles, mean output) are rejected; regression returns the median and deciles; free-text columns are silently skipped (we re-typed store names as categorical); classification must be named `binary_classification`; transient transport errors were retried with backoff.

## 6. Suitability ranking (for Kumo, from these runs)

| Rank | Dataset | Mean Kumo vs LightGBM | Best use case for Kumo |
|---|---|---|---|
| 1 | Synerise RecSys 2025 | +5% | Category propensity, 14 days (+6%) |
| 2 | FreshRetailNet-50K | -4% | Stockout-censored demand recovery (+7%) |
| 3 | Amazon Reviews 2023 (All_Beauty) | -14% | Negative-review risk (-9%) |
| 4 | RelBench rel-amazon | -22% | Customer LTV, 3 months (-11%) |
| 5 | Dominick's (orange juice) | -31% | Next-week units at posted price (-4%) |
| 6 | RelBench rel-hm (H&M) | -39% | Customer churn, 7 days (-8%) |
| 7 | Taobao-MM | -68% | Click propensity (-68%) |

*Raw per-model metrics, confidence intervals and full request manifests: `results/*.json`. Code: `scripts/`.*
