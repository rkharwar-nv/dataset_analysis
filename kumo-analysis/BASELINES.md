# How the comparison models ("baselines") were built

Kumo's answers were compared with two kinds of yardstick, both **built by us for this study**:

1. **Expert model**: a LightGBM model (free, open-source, from Microsoft) with inputs we designed by hand, trained on past data for each question. It stands in for what a data-science team would build.
2. **Rule of thumb**: a one-line rule a business could use without any data science.

This document lists, for every question, **what data each expert model learned from, which inputs it was given, and how it was configured**, so the comparison can be checked and reproduced. All models ran on this machine (4 CPU cores, 16 GB memory, no GPU). Each trained in 15–60 seconds, was used once to score the test rows, and was then discarded. The code is in `scripts/`; the exact input list for each run is also saved in `results/<file>.json` under `lightgbm_setup`.

## Ground rules that apply to every model

- **No peeking at the future.** Every input is calculated only from data **before** the date being predicted. The expert model trains on earlier periods and is scored on the same later period, and the same customers or products, that Kumo was asked about.
- **Same test rows.** Kumo, the expert model and the rule of thumb are all scored on the identical held-out rows (usually 10,000).
- **Standard settings, not heavily tuned.** We used common, sensible LightGBM settings (listed per section) with no long tuning search. A dedicated team could probably squeeze out a little more, so the bar is realistic rather than maximal.
- **What "inputs" means.** These are the facts a model gets about each customer or product, for example "number of purchases in the last 30 days". Data scientists call them *features*.

---

## Customer and product questions

### 1. H&M: which customers will stop buying next week?
*Results file: `relbench_rel-hm_user-churn.json`; code: `exp_relbench.py --part baseline`*

- **Learned from:** 300,000 past examples of "customer on a given Monday, did they buy anything in the next 7 days?", taken from 8 weekly dates (2020-07-20 to 2020-09-07).
- **Inputs (20):**
  - Purchases in the last 7, 30, 90 and 365 days, and ever: the count, total spend and average price for each window.
  - Days since the last purchase, and days since the first purchase (customer tenure).
  - Customer profile: age, club-member status, fashion-newsletter frequency, and the two newsletter/active flags.
- **Most influential inputs:** customer tenure, average price paid over the last year, age, and recent spend.
- **Settings:** binary classifier, 500 trees, learning rate 0.05, 63 leaves, 80% row and column sampling.
- **Rule of thumb:** not built for this question, so compared with a coin flip (0.5). A "days since last purchase" rule would likely score higher.

### 2. H&M: how much will each product sell next week?
*`relbench_rel-hm_item-sales.json`*

- **Learned from:** 300,000 product-week examples from the same 8 dates.
- **Inputs (37):**
  - The product's sales over the last 7, 30, 90 and 365 days and ever: units, revenue and average price.
  - Days since last and first sale.
  - Product attributes: product type and group, colour, department, section, garment group and appearance.
- **Most influential inputs:** department, product type, colour, and days since the last sale.
- **Settings:** regression minimizing absolute error, otherwise as above.
- **Rule of thumb:** predict the typical (median) value for every product, which is 0.

### 3–6. Amazon (RelBench): customer churn, customer spend, product churn, product sales value (next 3 months)
*`relbench_rel-amazon_user-churn.json`, `…_user-ltv.json`, `…_item-churn.json`, `…_item-ltv.json`*

- **Learned from:** 300,000 examples per question from 8 quarterly dates (2014-01-02 to 2015-10-01). The test date is 2016-01-01.
- **Inputs (23–24):**
  - Reviews written (customer questions) or received (product questions) in the last 7, 30, 90 and 365 days and ever: the count, total and average star rating, and total and average product price.
  - Days since last and first review.
  - Product price, for the product questions.
- **Most influential inputs:** tenure, total activity ever, days since last activity, and recent spend.
- **Settings:** classifier for churn; absolute-error regression for spend and sales value; 500 trees as above.
- **Rule of thumb:** the median value for spend and sales value. For churn, no rule was built, so it is compared with a coin flip (0.5); a "days since last review" rule would likely score higher.

### 7. Amazon Reviews 2023 (beauty): product review volume in the next 90 days
*`ar23_volume.json`; code: `exp_ar23.py`*

- **Learned from:** 75,747 product examples at 2021-07-01 and 2021-10-01. The test date is 2022-01-01.
- **Inputs (16):**
  - Reviews in the last 30, 90 and 365 days and ever, with the share that were negative.
  - Average star rating, and days since last and first review.
  - Price, brand/store (top 300 stores, the rest grouped), number of listed features, and description and title length.
- **Settings:** absolute-error regression, 400 trees, learning rate 0.05, 63 leaves.
- **Rule of thumb:** the median (0), plus "same as the last 90 days" (persistence).

### 8. Amazon Reviews 2023 (beauty): will a new review be negative (1–2 stars)?
*`ar23_negative.json`*

- **Learned from:** 100,000 reviews written in 2021. The test set is 10,000 reviews from 2022–2023.
- **Inputs (17):**
  - Everything in question 7, calculated up to the day before the review.
  - Whether the reviewer was a verified purchaser.
- **Settings:** classifier, 400 trees.
- **Rule of thumb:** the product's past share of negative reviews.

### 9–10. Online retailer (Synerise): buyer churn and category propensity, next 14 days
*`synerise_churn.json`, `synerise_propensity.json`; code: `exp_synerise.py`*

- **Learned from:** 35,005 examples for churn and 51,867 for propensity, at 2022-10-13 and 2022-10-27. These come from 50,000 sampled customers. The test uses the official challenge answers for 2022-11-10 to 11-23.
- **Inputs (29):**
  - Purchases in the last 7, 30, 90 and 365 days and ever: count, total and average price (price is an anonymized 0–99 band).
  - Days since last and first purchase.
  - The same counts and recency for add-to-cart and remove-from-cart events.
- **Settings:** classifier, 400 trees. We also trained a second, smaller version on only 3,000 examples, the same number Kumo saw.
- **Rule of thumb:** days since the customer's last purchase.

### 11. Taobao: will the shopper click the item shown?
*`taobao_click.json`; code: `exp_taobao.py`*

- **Learned from:** 335,714 impressions from a separate group of 30,000 users. The test is 10,000 impressions from 10,000 other users.
- **Inputs (11):**
  - Item category, city and province.
  - The user's number of past impressions and past click rate.
  - The item's past impressions and click rate.
  - The category's overall click rate.
  - The user's past impressions and click rate in this category.
- **Settings:** classifier, 400 trees, plus a 3,000-example version.
- **Rule of thumb:** the user's own past click rate.

### 12. H&M: top-12 recommendations per customer
*`relhm_recs.json`; code: `exp_recs.py`*

- **Learned from:** 67,644 customer-product candidate pairs at 2020-09-07, labeled by whether the customer bought that product the following week.
- **Inputs (4):**
  - How many times this customer bought this product before, and days since they last did.
  - The product's sales rank last week, and its unit sales last week.
- **Settings:** classifier, 300 trees, 31 leaves.
- **Rules of thumb:** "best sellers last week", and "products you bought recently, then best sellers".

---

## Demand and pricing questions

### 13. Dominick's orange juice: units per store and product next week
*`dominicks_demand.json`; code: `exp_dominicks.py demand`*

- **Learned from:** 96,829 store-product-weeks, weeks 248–347 (1994–1996). The test is 8,000 store-product-weeks from weeks 348–399.
- **Inputs (24):**
  - Store, product, brand and pack size.
  - Week of year.
  - This week's price: per carton, per ounce, and relative to the product's usual price.
  - Whether it's on promotion, and the promotion type.
  - The cheapest price per ounce in the juice aisle this week, and how many juice products are on promotion.
  - Units sold 1, 2 and 4 weeks ago, the 8- and 26-week averages, and last week's price.
  - Store neighborhood demographics: income, education, ethnic mix, household size, share aged over 60, and population density.
- **Settings:** count-data (Poisson) regression, 800 trees, learning rate 0.03, 63 leaves.
- **Also compared:** a classic economics model (log-log regression with a separate baseline per store and product, and a price effect per brand).
- **Rules of thumb:** last week's units, and the 8-week average.

### 14. Dominick's orange juice: price sensitivity (what if price goes up or down 10%?)
*`dominicks_elasticity.json`*

- The model from question 13 is reused. 1,500 test store-weeks are re-scored at 0.9×, 1.0× and 1.1× the actual price, and the change in predicted units gives the price sensitivity. Kumo Tabular and the economics model were scored the same way.

### 15. Dominick's orange juice: 12-week forecast with the promotion plan known
*`dominicks_horizon.json`; code: `exp_dominicks.py horizon`*

- **Learned from:** 5 earlier 12-week periods on other store-product series. The test is 200 store-product series, weeks 348–359.
- **Inputs (23):**
  - Store, product, brand, pack size, how many weeks ahead, and week of year.
  - The planned price and promotion for that week, plus the aisle-level price and promotion context, as in question 13.
  - Sales at the forecast start: the last week's units, the 8- and 26-week averages, and the price at the start.
  - Store demographics.
- **Settings:** Poisson regression, 600 trees, 31 leaves.
- **Rule of thumb:** the 8-week average at the forecast start, repeated for all 12 weeks.

### 16. FreshRetailNet: daily sales per store and product for the next 7 days
*`fresh_forecast.json`; code: `exp_fresh.py`*

- **Learned from:** 140,000 store-product-days from 5 earlier weekly start dates on 4,000 training series. The test is 500 other series over the official 7-day evaluation week.
- **Inputs (30):**
  - City, store, store group, and product category (two levels).
  - Days ahead, and day of week.
  - Known in advance for the target day: discount, holiday flag, promotion flag, rain, temperature, humidity and wind.
  - Sales 1–7 days ago; the 7-, 14- and 28-day averages; and 28-day variability.
  - Stockout hours in the last 7 days, the 28-day average on fully in-stock days, and the average for the same weekday over the last 4 weeks.
- **Settings:** absolute-error regression, 600 trees, learning rate 0.03, 63 leaves.
- **Rules of thumb:** same weekday last week; the 7-day average; and the 28-day in-stock average.

### 17. FreshRetailNet: sales lost to empty shelves
*`fresh_censor.json`*

- **How it's tested:** on days when the shelf was full all day, we hide the evening hours, as if the shelf had run empty, and ask each model to estimate the hidden sales. The real sales are known, so the estimate can be checked. Training uses 59,583 such hidden hours from 4,000 other series.
- **Inputs (22):**
  - Store and product identifiers.
  - The hour, and the hour the shelf "ran out".
  - Sales so far that day, and the usual share of daily sales that happens before that hour.
  - The usual share for the hidden hour, for this product and across all products.
  - Day of week, discount, holiday, promotion and weather.
  - The rule-of-thumb estimate itself.
- **Settings:** squared-error regression, 500 trees, learning rate 0.03, 63 leaves.
- **Rule of thumb:** scale the sales so far by this product's usual hourly sales pattern.

---

## What Kumo received, for comparison

- **Kumo Relational** (questions 1–12 and the Dominick's raw-tables run) received **none of the inputs above**. It got the raw tables (customers, products, purchases, reviews, cart events) and worked out the patterns itself from 1,000–5,000 worked examples per request.
- **Kumo Tabular** (questions 13–17) received **the same input columns as the expert model**, but only 10,000 worked examples instead of the full training set.
- **Kumo Forecast** received only each series' own sales history (plus price or stock-status history), and nothing about future prices or promotions.
