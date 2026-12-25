# Real Estate Housing Price Prediction

## Project Overview

In this project, I used the California Housing dataset to predict median house values using three regression models: Ordinary Least Squares (OLS), Ridge Regression and Lasso Regression. The main goal was to understand how feature engineering, data preprocessing and regularization affect prediction performance.

## Dataset

The [California Housing dataset](https://raw.githubusercontent.com/ageron/handson-ml2/master/datasets/housing/housing.csv) contains 20,640 records and 10 columns. It includes information about housing areas rather than individual property listings.

- **Input features:** Longitude, latitude, median housing age, total rooms, total bedrooms, population, households, median income and ocean proximity.
- **Target variable:** `median_house_value`.
- **Missing values:** 207 values in `total_bedrooms`.

## Tools and Libraries

- Python and Jupyter Notebook / Google Colab
- Pandas and NumPy for data handling
- Matplotlib and Seaborn for visualization
- Scikit-learn for preprocessing, model training and evaluation

## Project Workflow

1. **Import libraries:** Load the packages required for the project.
2. **Load the dataset:** Read the housing CSV file directly from its online source.
3. **Understand the dataset:** Check its shape, column names, data types and summary statistics.
4. **Check missing values:** Identify columns that need imputation.
5. **Separate features and target:** Use median house value as the target and the remaining columns as inputs.
6. **Exploratory Data Analysis (EDA):** Plot a histogram of median house values and a correlation heatmap to understand the distribution and relationships between numerical variables.
7. **Feature engineering:** Create three ratio-based features: `rooms_per_household`, `bedrooms_per_room` and `population_per_household`.
8. **Explore interaction features:** Demonstrate an interaction by multiplying median income and median housing age. The actual pairwise interactions are generated later in the preprocessing pipeline.
9. **Split the dataset:** Use 80% of the data for training (16,512 records) and 20% for testing (4,128 records), with `random_state=42`.
10. **Handle multicollinearity:** Identify highly correlated numerical features using the training data and a correlation threshold of 0.95. The `households` column is excluded from the model inputs, while the engineered ratios are retained.
11. **Build the preprocessing pipeline:** Apply median imputation, standardization and degree-2 interaction features to numerical data. Apply most-frequent imputation and one-hot encoding to categorical data. Combine these transformations using `ColumnTransformer`.
12. **Train OLS Regression:** Fit a linear regression model without regularization.
13. **Train Ridge Regression:** Apply L2 regularization and tune alpha using five-fold cross-validation and RMSE.
14. **Train Lasso Regression:** Apply L1 regularization and tune alpha using the same cross-validation approach.
15. **Evaluate the models:** Compare RMSE, MAE and R² on the test set.
16. **Visualize actual vs. predicted values:** Compare predictions against actual house values using scatter plots.
17. **Analyze residual distributions:** Plot prediction errors to understand their distribution.
18. **Plot residuals vs. predicted values:** Look for patterns in prediction errors.
19. **Identify the best model:** Select the model with the lowest test RMSE.

## Models Used

| Model | Description | Best alpha |
| --- | --- | ---: |
| OLS | Minimizes the sum of squared prediction errors without regularization. | Not applicable |
| Ridge | Uses an L2 penalty to shrink regression coefficients. | 1000 |
| Lasso | Uses an L1 penalty that can shrink some coefficients to zero. | 100 |

Ridge and Lasso were tuned using `GridSearchCV` with five-fold cross-validation. Ridge alpha values were 0.1, 1, 10, 100 and 1000; Lasso alpha values were 0.1, 1, 10 and 100.

## Evaluation Metrics

- **RMSE (Root Mean Squared Error):** Measures prediction error and gives greater weight to large errors. Lower is better.
- **MAE (Mean Absolute Error):** Measures the average absolute difference between actual and predicted values. Lower is better.
- **R² (Coefficient of Determination):** Measures how much of the target variation is explained by the model relative to a mean-value baseline. Higher is better.

## Model Performance

The following results are taken from the saved notebook outputs and rounded for readability.

| Model | RMSE | MAE | R² Score |
| --- | ---: | ---: | ---: |
| OLS | 66,342.54 | 45,980.21 | 0.6641 |
| Lasso | 66,466.47 | 46,388.54 | 0.6629 |
| Ridge | 67,559.44 | 47,804.97 | 0.6517 |

OLS performed best on this test split, with the lowest RMSE and MAE and the highest R² score. It explained approximately 66.41% of the variation in median house values. Lasso achieved a very similar result, while Ridge performed slightly worse.

## How to Run the Project

1. Download the notebook and open it in Jupyter Notebook or Google Colab.
2. Install the required libraries if they are not already available:

   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn
   ```

3. Run all notebook cells in order. An internet connection is required to load the dataset from GitHub.
4. Review the model comparison table and visualizations.

## Conclusion

Through this project, I learned how to prepare a real-world housing dataset, create meaningful features, handle missing values and reduce multicollinearity. I also explored how regularization affects regression models and how different evaluation metrics help compare their performance.

Although Ridge and Lasso are useful for controlling model complexity, OLS performed slightly better in this experiment. This does not mean that OLS is always the best model; the results depend on the dataset, preprocessing, parameter choices and train-test split.

One possible improvement would be to examine multicollinearity again after generating interaction features, since the current correlation-based filtering takes place before those features are created.
