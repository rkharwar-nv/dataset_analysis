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
