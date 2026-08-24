# Housing Price Prediction & Explainable Modeling

## Overview

This project analyzes residential housing prices using the **Ames Housing Dataset**, with the goal of understanding which property characteristics are most strongly associated with sale price and developing an interpretable model for housing price prediction.

The project was originally completed as a regression methods project and focuses on the practical challenges of working with real-world tabular data, including missing values, categorical variables, nonlinear relationships, multicollinearity, outliers, and influential observations.

> **Dataset:** Ames Housing Dataset  
> **Location:** Ames, Iowa  
> **Target:** `SalePrice`  
> **Observations:** ~1,460 residential property sales  
> **Predictors:** 79 explanatory variables  
> **Tools:** R, tidyverse, car, MASS, corrplot, caret

---

## Research Questions

The analysis focuses on five main questions:

1. Which housing characteristics are most strongly associated with sale price?
2. How do structural features interact to influence housing prices?
3. What is the effect of location and categorical features after controlling for structural characteristics?
4. Can multiple linear regression adequately explain variation in housing prices?
5. How can the fitted model be used to predict housing prices while accounting for uncertainty?

---

## Data Preparation

The dataset contains a mixture of numeric and categorical variables and substantial missingness. Missing values were handled according to the meaning of each variable rather than applying a single generic imputation strategy.

### Missing Values

A total of 19 variables contained missing values.

#### Structural absence

For variables where missingness indicates that a feature does not exist, missing values were recoded as `"None"`.

Examples include:

- Garage-related variables
- Basement-related variables
- Fireplace quality
- Masonry veneer type
- Pool quality
- Alley access
- Fence

This distinction is important because a missing garage, for example, represents a property with **no garage**, rather than an unknown garage type.

#### Numeric variables

Different strategies were used depending on the variable:

- `LotFrontage`: median imputation within `Neighborhood`
- `MasVnrArea`: replaced missing values with 0
- `GarageYrBlt`: replaced missing values with 0
- `Electrical`: imputed using the mode

`MiscFeature` was removed because of its extremely high proportion of missing values and limited usefulness.

### Categorical Variables

Categorical variables were reviewed based on their number of levels and frequency.

Three strategies were used:

1. **Retain meaningful categories**
   - `Neighborhood`
   - `HouseStyle`
   - `SaleType`
   - `SaleCondition`
   - `RoofStyle`
   - `RoofMatl`
   - `Foundation`
   - `Heating`
   - `Functional`

2. **Preserve `"None"` as a meaningful category**
   - Garage variables
   - Basement variables
   - Fireplace variables
   - Masonry veneer

3. **Group rare categories into `"Other"`**
   - `Exterior1st`
   - `Exterior2nd`
   - `Condition1`
   - `Condition2`

Categories occurring in less than 2% of observations were considered rare for this grouping step.

---

## Exploratory Data Analysis

### Target Variable

`SalePrice` showed strong right skewness. A logarithmic transformation was therefore considered to improve linearity and stabilize variance.

The transformed response,

```text
log(SalePrice)
```

provided a more symmetric distribution and was subsequently used in the preferred modeling approach.

### Important Numeric Predictors

Several variables showed strong positive associations with sale price:

| Variable | Approx. Correlation with SalePrice |
|---|---:|
| OverallQual | 0.79 |
| GrLivArea | 0.71 |
| GarageCars | 0.64 |
| GarageArea | 0.62 |
| TotalBsmtSF | 0.61 |

The analysis also identified substantial correlations between some predictors:

- `GarageCars` and `GarageArea`: ~0.88
- `GrLivArea` and `TotRmsAbvGrd`: ~0.83

These relationships motivated further investigation of multicollinearity and model stability.

### Categorical Predictors

Boxplots showed meaningful differences in sale prices across categories such as:

- `Neighborhood`
- `KitchenQual`
- `FireplaceQu`
- `Exterior1st`

This suggested that categorical variables could provide substantial predictive information beyond structural characteristics.

---

## Modeling Strategy

The modeling process progressively increased model complexity while monitoring model fit and diagnostics.

### Model 1 — Baseline Regression

The initial model used major structural predictors such as:

- `OverallQual`
- `GrLivArea`
- `GarageCars`
- `TotalBsmtSF`
- `YearBuilt`
- `LotArea`

### Model 2 — Additional Features

The second model incorporated:

- `Neighborhood`
- `KitchenQual`
- `FullBath`
- Additional categorical and structural variables

### Model 3 — Interaction Terms

Interaction terms were introduced to capture non-additive relationships between important housing characteristics.

Examples include:

```text
OverallQual × GrLivArea
OverallQual × GarageCars
OverallQual × TotalBsmtSF
GrLivArea × GarageCars
GrLivArea × TotalBsmtSF
```

### Model 4 — Nonlinear Terms

Polynomial terms were added for variables where exploratory analysis suggested nonlinear relationships.

The expanded model was subsequently simplified using backward elimination based on AIC.

---

## Model Comparison

The initial models showed substantial improvement as additional features and nonlinear relationships were incorporated.

| Model | Adjusted R² | AIC | BIC |
|---|---:|---:|---:|
| Model 1 | 0.7600 | 35012.38 | 35044.10 |
| Model 2 | 0.8259 | 34573.69 | 34763.99 |
| Model 3 | 0.8749 | 34095.53 | 34312.26 |
| Model 4 | 0.8752 | 34095.77 | 34333.65 |
| Final | **0.8754** | **34088.55** | **34300.00** |

The final model provided a strong improvement over the baseline while maintaining a more manageable level of complexity.

---

## Model Diagnostics

The regression models were evaluated using several diagnostic techniques.

### Heteroskedasticity

The initial model showed a megaphone-shaped residual pattern, indicating non-constant variance.

A logarithmic transformation of `SalePrice` substantially improved the residual structure.

### Residual Normality

Q-Q plots showed heavy tails and several extreme observations in the original model.

Because the dataset is relatively large, visual diagnostics were emphasized alongside formal normality testing.

### Influential Observations

Influence diagnostics identified several observations with unusually large influence, including:

- Observation 314
- Observation 524
- Observation 1299

Observation 1299 was particularly unusual because it represented a very high-quality, unusually large property that sold for substantially less than expected.

### Transformations

The analysis used:

- `log(SalePrice)`
- `log(LotArea)`
- `log(TotalBsmtSF)`

These transformations helped reduce skewness, stabilize variance, and improve the linearity of important relationships.

---

## Robust Regression

Because several observations had substantial influence on ordinary least squares estimates, a **Huber robust regression model** was also investigated.

The Huber loss function reduces the influence of extreme observations without completely discarding them.

The robust model produced more consistent residual behavior across neighborhoods and reduced the sensitivity of the fitted model to extreme properties.

An important observation was that robust regression produced larger residuals for some extreme houses. This is expected because those observations receive less weight when estimating the model coefficients.

---

## Key Findings

### 1. Overall Quality

`OverallQual` was the strongest individual predictor of housing price.

Its association with `log(SalePrice)` was positive, although its marginal effect depended on interactions with variables such as living area and basement size.

### 2. Living Area

`GrLivArea` was strongly associated with sale price.

The final model estimated a positive association between above-ground living area and `log(SalePrice)`, while interactions indicated that the marginal effect of additional living space depends on other characteristics of the property.

### 3. Lot Size

`log(LotArea)` was an important predictor in the final model.

The estimated coefficient was approximately **1.192**, with a 90% confidence interval of approximately **[1.006, 1.378]**.

### 4. Year Built

`YearBuilt` was positively associated with sale price.

The estimated coefficient was approximately **0.00104**, with a 90% confidence interval of approximately **[0.00083, 0.00126]**.

### 5. Garage Capacity

Garage capacity was positively associated with housing prices. Both `GarageCars` and its nonlinear specification were significant in the final model.

### 6. Neighborhood

Neighborhood remained an important predictor after controlling for structural characteristics.

The model estimated particularly negative effects for:

- `IDOTRR`
- `BrDale`
- `OldTown`
- `Edwards`
- `MeadowV`

and particularly positive effects for:

- `Crawfor`
- `StoneBr`
- `NoRidge`
- `Veenker`
- `NridgHt`

These coefficients represent differences relative to the reference neighborhood while holding the other model variables constant.

---

## Influence Analysis

The analysis identified **88 observations** as potentially influential using combinations of:

- DFBETAs
- DFFITS
- Cook's Distance

Of these, 20 had high studentized residuals.

Most of these observations had negative residuals, suggesting that the model was more likely to **overestimate** the prices of these unusual properties.

Notable observations included:

| Observation | Studentized Deleted Residual | Interpretation |
|---|---:|---|
| 1299 | -9.74 | Unusual luxury property sold at an unexpectedly low price |
| 524 | -7.31 | Strong negative residual |
| 31 | -6.09 | Strong negative residual |
| 496 | -5.34 | Strong negative residual |

---

## Project Takeaways

This project demonstrated an end-to-end statistical modeling workflow:

```text
Raw Data
   ↓
Data Cleaning
   ↓
Missing-Value Treatment
   ↓
Categorical Feature Processing
   ↓
Exploratory Data Analysis
   ↓
Feature Selection
   ↓
Interaction & Nonlinear Features
   ↓
Model Comparison
   ↓
Residual Diagnostics
   ↓
Transformations
   ↓
Influence Analysis
   ↓
Robust Regression
   ↓
Interpretation
```

The most important lesson was that strong predictive modeling requires more than simply fitting a regression model. Understanding the structure of the data, diagnosing model failures, investigating influential observations, and selecting appropriate transformations were all critical to producing a more stable and interpretable model.

---

## Technologies

- **R**
- **tidyverse**
- **MASS**
- **car**
- **corrplot**
- **caret**
- Multiple Linear Regression
- Feature Engineering
- Interaction Terms
- Polynomial Regression
- Log Transformations
- Robust Regression
- Model Diagnostics
- Influence Analysis
- Confidence Intervals

---

## Future Improvements

For a portfolio-oriented version of this project, several extensions would make the analysis more suitable for an industry Data Science audience:

- Evaluate models using a held-out test set and cross-validation.
- Compare classical regression with Ridge, Lasso, Random Forest, and gradient-boosting models.
- Report predictive metrics such as RMSE and MAE.
- Use SHAP or permutation importance to explain nonlinear machine-learning models.
- Build a reproducible end-to-end prediction pipeline.
- Create a lightweight dashboard or interactive prediction application.

These extensions would allow the project to demonstrate both **statistical modeling and modern machine-learning workflows**.

---

## Author

**Ada Nguyen, Kyle Nguyen, and William Van Belle**

M.S. Applied Statistics and Data Science  
Villanova University

Course: **STAT 8406 — Regression Methods**
