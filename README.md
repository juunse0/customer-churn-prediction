# Predicting streaming cancellations

If a streaming service can contact only one subscriber in five, which accounts should it review first?

**Logistic regression identified 65 of the 157 cancellations in a shortlist of 100 people.** Selecting 100 people at random would identify 31.4 cancellations on average. The model therefore found about twice as many at the same contact budget. The dataset contains 500 synthetic subscribers from a university exercise.

![Precision at a 20% contact budget. Logistic regression 65%, tree 48.7%, random 31.4%.](precision.svg)

## What the model missed

Of the 100 people selected, 35 stayed. Another 92 subscribers cancelled outside the shortlist. That gives **65% precision and 41.4% recall**. The contact budget is a scenario assumption. No offer was sent, so these results cannot tell us how many cancellations an offer would prevent.

## Model comparison

| Model | Precision at 20% | ROC AUC | Average precision | Brier score ↓ |
|---|---:|---:|---:|---:|
| Training prevalence | 31.4% | 0.500 | 0.314 | 0.215 |
| Decision tree | 48.7% | 0.670 | 0.472 | 0.201 |
| Logistic regression | 65.0% | 0.772 | 0.636 | 0.172 |

[Fold results](scores.csv) show how much the estimates vary. Logistic regression found 10 to 16 cancellations per 20 selections. It also produced the lowest mean squared probability error (Brier score).

## Evaluation design

- Split customers into five stratified folds with seed 42. Train on 400 and score the remaining 100, rotating until everyone has one held-out prediction.
- Use hours watched, age, family membership and email click rate. Fit standardisation inside each training fold for logistic regression. Limit the tree to depth three and at least 20 records per leaf.
- Select the highest 20 scores in each fold. At a tied cutoff, count expected hits under a random tie-break. Fractional counts in the benchmark and tree results reflect this rule.
- Compare mean fold metrics. The constant benchmark estimates prevalence from each training sample. It assigns everyone the same risk, making its shortlist random.

This is a single synthetic snapshot. Testing on later months would show whether rankings hold over time. A randomised offer experiment would be needed to measure retention impact.

## Run the demo

Tested on Python 3.14. The default demo generates independent fictional records so its results differ from the table above.

~~~bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python churn.py
python -m unittest -v
python chart.py
~~~

The figure uses the included aggregate scores. The original notebook and customer records are excluded. To run the analysis on a compatible local CSV, use one complete row per subscriber and the following columns.

~~~csv
hours_watched,age,family_account,email_click_rate,cancelled_next_month
32.5,40,1,12.4,0
~~~

The click rate is a percentage from 0 to 100. Family membership and cancellation use 1 for yes and 0 for no. The example illustrates the schema. Supply at least five cases of each class.

~~~bash
python churn.py data/customers.csv --out local_scores.csv
~~~
