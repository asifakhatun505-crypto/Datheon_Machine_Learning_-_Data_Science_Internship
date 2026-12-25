# Multi-Class Benchmark Classification Pipeline – Iris Dataset

## Project Overview

In this project, I used the Iris dataset to build and compare two machine learning classification models: Logistic Regression and Decision Tree. The main goal is to predict the species of an iris flower based on its sepal and petal measurements.

I also explored the dataset, compared the performance of both models, and visualized their predictions using confusion matrices and decision boundaries.

## Dataset

The Iris dataset is available directly through `sklearn.datasets.load_iris()`, so no external CSV file is required.

- Total samples: 150
- Input features: 4
- Target classes: 3 (50 samples per class)
- Missing values: None

| Feature | Description |
| --- | --- |
| Sepal length | Length of the sepal in cm |
| Sepal width | Width of the sepal in cm |
| Petal length | Length of the petal in cm |
| Petal width | Width of the petal in cm |
| Species (target) | Setosa, Versicolor or Virginica |

## Tools and Libraries Used

- Python and Jupyter Notebook
- Pandas and NumPy for data handling
- Matplotlib and Seaborn for visualization
- Scikit-learn for preprocessing, model training and evaluation

## Project Workflow

1. **Import libraries:** Import the packages required for data analysis, visualization and machine learning.
2. **Load the dataset:** Convert the Iris dataset into a Pandas DataFrame.
3. **Understand the data:** Check the dataset shape, data types, missing values, class distribution and descriptive statistics.
4. **Exploratory Data Analysis (EDA):** Use a pairplot with histograms to explore feature distributions and relationships between flower species.
5. **Separate features and target:** Store the four numerical features in `X` and the species labels in `y`.
6. **Split the dataset:** Use an 80:20 stratified train-test split, with 120 training samples and 30 testing samples. Set `random_state=42` for reproducibility.
7. **Feature scaling:** Apply StandardScaler to the features used by Logistic Regression. Fit the scaler only on the training data to avoid data leakage.
8. **Train Logistic Regression:** Train the model using the scaled features and predict the species of the test samples.
9. **Train Decision Tree:** Train the model using the original, unscaled features because decision trees do not require feature scaling.
10. **Classification reports:** Check the precision, recall and F1-score for each species.
11. **Compare model performance:** Compare both models using accuracy, macro precision, macro recall and macro F1-score.
12. **Confusion matrix heatmaps:** Visualize correct and incorrect predictions for both models.
13. **Decision boundary visualization:** Train separate two-feature versions of both models using sepal length and sepal width to visualize their classification regions.
14. **Conclusion:** Identify the best-performing model or models based on macro F1-score.

## Model Performance

The following results were obtained in the notebook using all four input features:

| Model | Accuracy | Precision (Macro) | Recall (Macro) | F1-score (Macro) |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.9333 | 0.9333 | 0.9333 | 0.9333 |
| Decision Tree | 0.9333 | 0.9333 | 0.9333 | 0.9333 |

Both models achieved an accuracy of **93.33%**, correctly classifying 28 out of 30 test samples. Both also achieved a macro F1-score of **0.9333**.

## Visualizations

- **Pairplot:** Helps understand how the features are distributed and how the three species differ from one another.
- **Confusion matrix:** Shows that both models correctly classified all Setosa samples, while some Versicolor and Virginica samples were misclassified.
- **Decision boundaries:** Show how Logistic Regression and Decision Tree divide the feature space into different classification regions. These plots use only two features for visualization, while the reported performance scores come from models trained on all four features.

## How to Run the Project

1. Install the required libraries:

   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn notebook
   ```

2. Open `Multi_Class_Benchmark_Classification_Pipeline_Iris(1).ipynb` in Jupyter Notebook or Google Colab.
3. Run all cells in order to view the data analysis, model results and visualizations.

## Conclusion

Through this project, I learned how to build a complete multi-class classification workflow, starting from understanding the dataset and ending with model evaluation.

Both Logistic Regression and Decision Tree performed equally well on the test dataset, achieving 93.33% accuracy and the same macro F1-score. Therefore, neither model outperformed the other in this experiment. The results are based on a single train-test split, so further evaluation using cross-validation could help determine how consistently each model performs.
