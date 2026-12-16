# Penguin Species Classification (Palmer Penguins)

## Project Overview
This project trains and compares two PyTorch neural network models to classify penguin species (`Adelie`, `Chinstrap`, `Gentoo`) using the Palmer Penguins dataset.

## Student
* Baran Balta (VI250007)

## Dataset & Preprocessing
* `penguins` dataset from `seaborn` (`344` rows initially, `333` clean rows after dropping rows with missing values)
* Stratified `70%` train / `15%` validation / `15%` test split (`SEED=42`)
* `StandardScaler` fit only on the training split for numeric measurements, plus one-hot encoding for `island` and `sex`

## Final Results
* **Baseline Model (2 features: `flipper_length_mm`, `body_mass_g`):** Test Accuracy `<PASTE_BASE_ACC>`, Test Macro Recall `<PASTE_BASE_MACRO_RECALL>`
* **Improved Model (all features + Dropout + weight decay):** Test Accuracy `<PASTE_FULL_ACC>`, Test Macro Recall `<PASTE_FULL_MACRO_RECALL>` (per-class recall: Adelie `<PASTE_ADELIE_RECALL>`, Chinstrap `<PASTE_CHINSTRAP_RECALL>`, Gentoo `<PASTE_GENTOO_RECALL>`)
