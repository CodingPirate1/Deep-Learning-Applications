# Penguin Species Classification (Palmer Penguins)

## Project Overview
This project trains and compares two PyTorch neural network models to classify penguin species (Adelie, Chinstrap, Gentoo) using the Palmer Penguins dataset.

## Student
* Baran Balta (VI250007)

## Dataset & Preprocessing
* `penguins` dataset from `seaborn` (344 rows initially, 333 clean rows after dropping rows with missing values)
* Stratified 70% train / 15% validation / 15% test split (`SEED=42`)
* `StandardScaler` fit only on the training split for numeric measurements, plus one-hot encoding for `island` and `sex`

## Final Results
* **Baseline Model (2 features: `flipper_length_mm`, `body_mass_g`):** Test Accuracy `0.8200` (82.00%), Test Macro Recall `0.7182` (per-class recall: Adelie `0.9545`, Chinstrap `0.2000`, Gentoo `1.0000`)
* **Improved Model (all features + Dropout + weight decay):** Test Accuracy `1.0000` (100.00%), Test Macro Recall `1.0000` (per-class recall: Adelie `1.0000`, Chinstrap `1.0000`, Gentoo `1.0000`)
