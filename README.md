# AI-Assisted Human Oversight in Credit-Card Fraud Detection

**A Comparative Evaluation of Review-Routing Strategies under Analyst-Capacity Constraints**

Yinzhe Lu and Xi Chen · *Annals of Applied Sciences*, 7(1), 2026

[Paper on Google Scholar](https://scholar.google.com/citations?view_op=view_citation&hl=zh-CN&user=KvbWpxAAAAAJ&citation_for_view=KvbWpxAAAAAJ:d1gkVwhDpl0C) · [Study design](#study-design) · [How to run](#how-to-run) · [Study results](results/reference/results.csv)

If analysts can review only 5% of transactions, which cases should they see first? We study how the choice of a review queue changes both the number of frauds detected and the share of fraudulent transaction value captured.

## Study design

We train one XGBoost classifier and give all three policies the same test transactions, scores and review budget. Only the rule for ranking transactions changes.

| Policy | Which transactions enter the queue first? |
|---|---|
| S1 · Fraud score | Transactions with the highest predicted fraud scores |
| S2 · Fraud score and amount | Transactions with the highest weighted average of their score and amount percentile ranks, with equal weights by default |
| S3 · Uncertainty | Transactions with scores closest to 0.5, used as a proxy for uncertainty |

**Data and split.** We sort 284,807 ULB credit card transactions by time. The first 199,364 transactions include 384 frauds and form the training set. The remaining 85,443 include 108 frauds and form the test set. We use V1–V28 and Amount as features. Time determines the split and Class supplies the label.

**Model.** XGBoost uses 120 trees, maximum depth 6, learning rate 0.1 and seed 42. The positive-class weight equals the ratio of legitimate to fraudulent transactions in the training set. S3 uses an uncalibrated score and does not learn from analyst decisions.

**Review process.** Each policy ranks the full test batch and sends the top cases to analysts. The system releases the remaining transactions. We model an analyst as detecting 80% of the frauds sent for review. All detection counts are expectations under this assumption. We compare the queues with a model-only decision at a 0.5 threshold and a human-only review of every case.

| Research question | Experiment | Paper |
|---|---|---|
| How does staffing affect recall? | Review 0.5%, 1%, 2%, 5%, 10% or 20% of transactions | Table 3 |
| What does review cost? | At 5% capacity, vary the cost per review from 0.02 to 0.50 units of missed-fraud loss | Table 4 |
| How does transaction value affect prioritization? | At 5% capacity, vary the S2 amount weight from 0 to 1 in steps of 0.25 | Table 5 |
| How sensitive are the results to analyst performance? | At 5% capacity, vary analyst sensitivity from 60% to 90% | Table 6 |

## Findings reported in the paper

At 5% capacity, each queue contains 4,272 transactions. S1 sends 96 of the 108 frauds for review. At 80% sensitivity, that gives 76.8 expected detections, 31.2 expected misses and **71.1% recall**.

| Policy | Frauds sent for review | Expected recall | Expected missed frauds |
|---|---:|---:|---:|
| S1 | 96 | 71.1% | 31.2 |
| S2 | 32 | 23.7% | 82.4 |
| S3 | 31 | 23.0% | 83.2 |

The preferred queue depends on the objective. S1 detects more frauds by count. S2 at equal weights captures a larger expected share of fraudulent transaction value, 76.1% versus 71.9% for S1. Amount capture measures exposure and does not establish actual financial recovery.

![Expected recall across six review budgets, with model-only and human-only baselines](results/reference/figures/fig2_recall_capacity.png)

## How to run

Run the commands from the directory containing this README using Python 3.12.

### Explore the study results

The demo reads the [archived aggregate results](results/reference/results.json) with the Python standard library. It requires no raw data or package installation. Change the three arguments to explore a different review budget, sensitivity or unit cost.

```bash
python demo.py --capacity 5 --sensitivity 0.8 --cost 0.02
```

Capacity is a percentage. Sensitivity is a fraction between 0 and 1. One missed fraud costs one unit. Total cost equals expected missed frauds plus the number of reviews multiplied by the unit review cost.

### Train the model and generate figures

1. Download the [ULB credit card fraud dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud). Extract the file to `data/raw/creditcard.csv`. See [data preparation](data/README.md) for the schema and checksum.
2. Create a virtual environment and activate it using the commands for your system.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**macOS or Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

3. Install the dependencies and start the experiment.

```bash
python -m pip install -r requirements.txt
python run_experiment.py
```

The [experiment code](src/common.py) trains the classifier and evaluates each queue. The [plotting script](src/make_figures.py) uses the saved test scores and metrics to draw four figures. The study archive in `results/reference/` stays unchanged.

| Local output | Contents |
|---|---|
| `output/results.csv` | One row per policy and capacity |
| `output/results.json` | Model metrics, review queues, costs and amount-weight analysis |
| `output/figures/` | Precision–recall curve, capacity, cost and amount-weight plots |
| `output/environment.json` | Software versions and input checksum |
| `output/classifier.ubj` and `output/predictions.npz` | Local model and test-level data, excluded from version control |

To check the routing rules, cost calculations and data split, use `python -m unittest discover -s tests -v`. The split check requires the CSV.

## Citation

Lu, Y., & Chen, X. (2026). [AI-Assisted Human Oversight in Credit-Card Fraud Detection: A Comparative Evaluation of Review-Routing Strategies under Analyst-Capacity Constraints](https://scholar.google.com/citations?view_op=view_citation&hl=zh-CN&user=KvbWpxAAAAAJ&citation_for_view=KvbWpxAAAAAJ:d1gkVwhDpl0C). *Annals of Applied Sciences, 7*(1).
