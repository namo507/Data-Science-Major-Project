# Predicting income from census records

A random forest made **387 fewer false positives** than a decision tree in the recorded example, but it also missed five more positive cases. That trade-off is easy to overlook if you stop at accuracy.

This [Python study](Data%20Science%20June%20Major%20Project_Namit%20Shrivastava%20%281%29.py) compares five classifiers on the Adult income task. Each model sees the same train/test split. The script then works through the confusion matrices by hand, making it possible to trace a reported score back to individual counts.

## What changed between models?

The table reconstructs the validation arithmetic saved in the script for **8,140 test records**. Precision and recall refer to the second class in the matrix.

| Model | Accuracy | Precision | Recall | False positives | False negatives |
|---|---:|---:|---:|---:|---:|
| Random forest | **86.06%** | **75.55%** | 61.70% | 389 | 746 |
| Decision tree | 81.36% | 60.87% | **61.96%** | 776 | 741 |
| Linear SVM | 80.48% | 70.47% | 31.72% | 259 | 1,330 |
| Logistic regression | 78.97% | 62.94% | 29.47% | 338 | 1,374 |
| K-nearest neighbors | 77.48% | 55.27% | 30.95% | 488 | 1,345 |

For the forest, 1,202 of the 1,591 records predicted positive were correct. That gives 75.55% precision. Dividing those same 1,202 correct predictions by the 1,948 actual positives gives 61.70% recall. The denominator changes the question.

## From a row to a decision

```mermaid
flowchart TD
    A["adult.csv · 15 columns"] --> B["Inspect missing values and distributions"]
    B --> C["Encode eight categorical fields"]
    C --> D["14 predictors and one income label"]
    D --> E["One shared train/test split"]
    E --> F["Tree and forest"]
    E --> G["KNN and linear models"]
    F --> H["Confusion matrix and class metrics"]
    G --> H
```

## Run the comparison

Supply `adult.csv` in the repository root. The dataset is external. The script reads a header row and assigns names **by position** in this order.

```text
Age, Workclass, Fnlwgt, Education, education_num, marital_status,
occupation, relationship, race, sex, capital_gain, capital_loss,
hours_per_week, native_country, income
```

From an isolated Python environment in that directory, run the following commands. The pandas version keeps the `Series.ravel()` call used in the SVM section available.

```sh
python -m pip install "pandas>=2.2,<3" numpy matplotlib scikit-learn
python "Data Science June Major Project_Namit Shrivastava (1).py"
```

Use the confusion matrices printed by `gen_metrics` for a new run. The split is unseeded and the later hand calculations use fixed counts from the example above.

## Interpreting the comparison

The script encodes categories before splitting, leaves features on different scales and treats `Fnlwgt` as a predictor. Large numeric ranges can dominate nearest-neighbor distances. A useful follow-up would fit preprocessing on training folds, compare scaled models across repeated splits and check errors by subgroup. The predictors include race and sex, so these aggregate scores alone cannot establish suitability for decisions about individuals.
