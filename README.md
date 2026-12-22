# Credit-card fraud review under limited analyst capacity

If analysts can review only 5% of transactions, which 4,272 cases should they see? This study compares three queues on the same held-out transactions and the same XGBoost scores.

**Replication status · Partial.** Both runs favor ranking by fraud score at every tested capacity. Two Linux runs produced identical results JSON. The Linux results differ from the archived study on 12 of 18 recall values. [See the full comparison](results/linux/comparison.csv).

| Review policy | Archived recall | Linux recall | Linux frauds sent for review |
|---|---:|---:|---:|
| S1 · Highest fraud scores | 71.1% | 71.1% | 96 |
| S2 · Equal weight on score rank and amount rank | 23.7% | 23.0% | 31 |
| S3 · Scores closest to 0.5 | 23.0% | 23.7% | 32 |

At 5% capacity the test set contains 108 frauds. With analyst sensitivity set to 80%, S1 gives 96 × 0.8 / 108 = 71.1% expected recall. Unreviewed transactions are released. Analyst outcomes are simulated. S3 uses an uncertainty heuristic on uncalibrated scores. The model predicts fraud, and the routing rules select cases for review.

![Expected recall across six review capacities in the Linux run](results/linux/figures/fig2_recall_capacity.png)

## Explore without downloading transaction data

Run these commands from the repository root in Python 3.12. The demo and comparison use only the standard library. Change capacity in percent, analyst sensitivity or review cost per case. One missed fraud costs one unit.

```bash
python demo.py --run linux --capacity 5 --sensitivity 0.8 --cost 0.02
python demo.py --run reference --capacity 5
python compare.py results/reference
python compare.py results/linux
```

## Train and evaluate

1. Follow [the data instructions](data/README.md).
2. Create a Python 3.12 environment with `python -m venv .venv`. Activate with `source .venv/bin/activate` on Linux or `.venv\Scripts\Activate.ps1` in Windows PowerShell.
3. Run the commands below. The full run was checked on Linux x86-64 CPU. Windows behavior remains unverified.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python reproduce.py
python compare.py output
```

Each run replaces the local files in `output/`. It leaves both archived directories untouched. Keep the model, row-level predictions and labels private. The workflow runs seven checks without the CSV. The eighth checks the chronological split when the CSV is present. A successful test run checks code and data invariants. Read the comparison separately to assess agreement with the article.

## Reading the results

| Article table | Row parameter in comparison.csv | Archive matches | Linux matches |
|---|---|---:|---:|
| 3 · Recall and expected missed frauds | Capacity fraction | 36/36 | 12/36 |
| 4 · Cost at 5% capacity | Unit review cost | 25/25 | 15/25 |
| 5 · Exposure versus recall | Amount weight | 15/15 | 9/15 |
| 6 · Sensitivity at 5% capacity | Analyst sensitivity | 16/16 | 8/16 |

The counts include related quantities and repeated baselines. They describe agreement at printed precision, not independent statistical tests. Table 6 is derived from the deferred counts. The reference files came from the supplied experiment archive. The article values in compare.py are comparison targets only. Training does not read them.

The preferred S2 weight for expected amount capture changes from 0.25 (78.1%) to 0.50 (75.1%) among the five tested settings. At weight 0.25 the Linux value is 71.0%. Treat that choice as unresolved. Baseline average precision also changes from 0.80284 to 0.81032, so review-queue tie handling alone cannot explain the discrepancy. The archived classifier, ordered split identifiers and prediction vector would help isolate the difference.

## Methods and artifacts

- [Experiment](src/common.py) · First 70% by time for training, 29 features, seed 42, 120 trees, four threads. Original sort behavior retained, including unspecified ordering of tied scores.
- [Figures](src/make_figures.py) · The precision–recall curve uses saved scores from the same training pass. The remaining panels use aggregate results.
- [Linux environment](results/linux/environment.json) · Input checksum and package versions. [Reference](results/reference/results.json) and [Linux](results/linux/results.json) outputs are separate.
- Cost is a simplified sum of review expense and missed frauds. It excludes false-positive losses. The queue is ranked over the entire test batch and assumes fixed analyst sensitivity.

## Related article

Yinzhe Lu and Xi Chen (2026). AI-Assisted Human Oversight in Credit-Card Fraud Detection: A Comparative Evaluation of Review-Routing Strategies under Analyst-Capacity Constraints. *Annals of Applied Sciences, 7*(1).

This draft carries no software license. Dataset terms are separate.
