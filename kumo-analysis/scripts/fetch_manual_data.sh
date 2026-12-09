#!/usr/bin/env bash
# Downloads the two datasets that are not on Hugging Face (Dominick's and Synerise) into data/raw/
# and checks them against the checksums of the files used for the published results.
# Read and accept each provider's terms before downloading:
#   Dominick's: https://www.chicagobooth.edu/research/kilts/research-data/dominicks
#   Synerise:   https://recsys.synerise.com/
set -euo pipefail
RAW="$(cd "$(dirname "$0")/.." && pwd)/data/raw"
mkdir -p "$RAW/dominicks" "$RAW/synerise"

B="https://www.chicagobooth.edu/-/media/enterprise/centers/kilts/datasets/dominicks-dataset"
cd "$RAW/dominicks"
curl -fsSL -o wrfj_csv.zip "$B/movement_csv-files/wrfj.zip"
curl -fsSL -o upcrfj.zip "$B/upc-files/upcrfj.zip"
curl -fsSL -o demo_stata.zip "https://www.chicagobooth.edu/boothsitecore/docs/dff/store-demos-customer-count/demo_stata.zip"
unzip -o -q wrfj_csv.zip && unzip -o -q upcrfj.zip && unzip -o -q demo_stata.zip

cd "$RAW/synerise"
curl -fSL -o challenge_dataset.tar.gz "https://data.recsys.synerise.com/dataset/challenge_dataset.tar.gz"
tar xzf challenge_dataset.tar.gz

cd "$RAW"
sha256sum -c <<'EOF'
ba2111c84bb141013a463feee45d18ad1057019a6ceb5c0232c45cef0fc894b4  dominicks/wrfj.csv
93e8272f49a53198306a2cf55744fa854b904ea9cb79a4fc175432c6b05e8135  dominicks/upcrfj.txt
a526b3105bf8c9074b5a898525865d459f4bd0b6082ac49d845dcdaf4f0daabc  dominicks/demo.dta
2c604777dafc4151e2e8ebef8559abc60f232fa5e88f88ccf7284c92f144e5c3  synerise/input/product_buy.parquet
10d83528cf9af520c23f33b7153ad01417f46d28df19c840c8f80c139796c78d  synerise/input/add_to_cart.parquet
86377c93ec9cd616e1b457da84992399e24bf9e8411bdd77287e7317ada59d28  synerise/input/remove_from_cart.parquet
75c381d8b5ac86aa793a2b39a7572544faf3a9a4b7c408e9de4386796c56bb69  synerise/input/relevant_clients.npy
a5cb327dbf2f9d514d08fa04400dcb36693505c92009f47ab63e53c6a002711b  synerise/product_properties.parquet
421fb4d956ec198bda8c411b0d0d5feb11e67f99b02ae59da118e6ed521069fb  synerise/target/train_target.parquet
0cdadca6fa230c9ab6563b386ce1c55fffcd7ea0052dcf2440971a3cc2bd80f1  synerise/target/propensity_category.npy
EOF
