# Data acquisition

Use the ULB credit card dataset from [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) or the original study copy. The study archive also identifies [OpenML 42175](https://www.openml.org/search?type=data&id=42175). Follow the provider's access and reuse terms.

Place the extracted CSV at `data/raw/creditcard.csv`. Preserve the source row order, field names and numeric precision. Expected fields are Time, V1 through V28, Amount and Class. The study copy contains 284,807 rows and 492 frauds. The time split yields 199,364 training rows (384 frauds) and 85,443 test rows (108 frauds).

SHA-256 of the tested study CSV is `912d4a2a98136f2eef7e612a2c9bb691f200bf80e5405aad68e3805a8a4efc0d`. Exports can differ in quoting and line endings. The runner warns on checksum mismatch and records the actual digest. Investigate any mismatch before drawing conclusions. Do not commit raw data.
