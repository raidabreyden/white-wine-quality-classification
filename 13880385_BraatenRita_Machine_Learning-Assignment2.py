# Student ID: 13880385
# Name: Rita Astrid Biscaia Braaten

# Import essential packages
import streamlit as st  # Package to design a web app
import pandas as pd  # Package for data analysis
import matplotlib.pyplot as plt  # Package for data visualization
import seaborn as sns  # Package for statistical visualization

from sklearn.model_selection import train_test_split  # Split the dataset into training and testing sets
from sklearn.tree import DecisionTreeClassifier  # Decision Tree classifier
from sklearn.ensemble import RandomForestClassifier  # Bagging classifier
from sklearn.ensemble import GradientBoostingClassifier  # Boosting classifier
from sklearn.metrics import accuracy_score  # Evaluate model accuracy
from sklearn.metrics import precision_score  # Calculate precision
from sklearn.metrics import f1_score  # Calculate F1 score
from sklearn.metrics import confusion_matrix # Evaluate classification errors

####################################################################
# PART 1: Load the dataset and data analysis
####################################################################

# Create the web application title
st.title("White Wine Quality Classification")

# Display a description of the web application
st.write("Train and compare machine learning models to predict white wine quality. \n\n Name: Rita Astrid Biscaia Braaten - Student ID: 13880385")

# Load the white wine dataset into a DataFrame
df = pd.read_csv("winequality-white.csv", sep=";")

# Display the dataset overview heading
st.subheader("Dataset Overview")

# Display the dimensions of the dataset
st.write("Dataset shape:", df.shape)

# Display the number of duplicate observations
st.write("Duplicate rows:", df.duplicated().sum())

# Allow the user to display detailed dataset information
if st.checkbox("Show Detailed Dataset Information"):

    # Display the first five rows of the dataset
    st.subheader("First Five Observations")
    st.dataframe(df.head(5))

    # Display the column names
    st.write("Column names:", df.columns.tolist())

    # Display the data types of each column
    st.subheader("Data Types")
    st.write(df.dtypes)

    # Display descriptive statistics
    st.subheader("Descriptive Statistics")
    st.dataframe(df.describe())

    # Check for missing values
    st.subheader("Missing Values")
    st.write(df.isnull().sum())


####################################################################
# PART 2: EDA (Exploratory Data Analysis)
####################################################################

# Display the EDA section heading
st.subheader("Exploratory Data Analysis")

# Create a distribution chart of white wine quality
fig = sns.displot(df['quality'])

# Add a title to the distribution chart
plt.title("Distribution of White Wine Quality", fontsize=18)

# Display the distribution chart in the web application
st.pyplot(fig.figure)

# Explain the class imbalance in the dataset
st.write("The distribution shows that wine quality categories 5 and 6 occur more frequently than categories 3 and 9. This class imbalance may make less frequent quality categories more difficult to predict.")

# Allow the user to select a feature
selected_feature = st.selectbox("Select a feature", df.columns[:-1])

# Create a scatter plot using the selected feature
ax = df.plot(x=selected_feature, y="quality", style="+")

# Display the selected feature as the x-axis label
plt.xlabel(selected_feature, fontsize=18)

# Add a label to the y-axis
plt.ylabel("Wine Quality", fontsize=18)

# Display a title based on the selected feature
plt.title("Relationship Between " + selected_feature + " and Wine Quality", fontsize=18)

# Display the scatter plot in the web application
st.pyplot(ax.figure)


####################################################################
# PART 3: Data Preprocessing and Data Splitting
####################################################################

# Display the data preprocessing section heading
st.subheader("Data Preprocessing")

# Remove duplicate observations from the dataset
df_clean = df.drop_duplicates()

# Explain why duplicate observations are removed
st.write("Duplicate observations are removed to reduce the risk of identical samples appearing in both the training and testing datasets.")

# Display the original dataset size
st.write("Original dataset shape:", df.shape)

# Display the cleaned dataset size
st.write("Cleaned dataset shape:", df_clean.shape)

# Define the independent variables (features)
X = df_clean.drop('quality', axis=1)

# Define the dependent variable (target)
y = df_clean['quality']

# Display the shape of the features
st.write("Feature shape:", X.shape)

# Display the shape of the target
st.write("Target shape:", y.shape)

# Display the data splitting section heading
st.subheader("Training and Testing Sets")

# Allow the user to select the test data size
test_size = st.slider("Select the test data size:", 0.1, 0.5, 0.3)

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=test_size, random_state=8)

# Display the training set size
st.write("Training set size:", X_train.shape[0])

# Display the testing set size
st.write("Testing set size:", X_test.shape[0])



####################################################################
# PART 4: Train Machine Learning Models
####################################################################

# Display the model training section heading
st.subheader("Machine Learning Models")

# Explain the model training approach
st.write("All three models are trained using the same training dataset and a fixed random state to ensure reproducible results.")

# Explain the Decision Tree model
st.write("Decision Tree: A single classification tree with a maximum depth of 8 to reduce the risk of overfitting.")

# Explain the Random Forest model
st.write("Random Forest: An ensemble learning method based on bagging that combines multiple decision trees to reduce variance.")

# Explain the Gradient Boosting model
st.write("Gradient Boosting: An ensemble learning method that sequentially trains weak learners to reduce prediction errors.")

# Create a Decision Tree with limited depth and a fixed random state
dt_model = DecisionTreeClassifier(max_depth=8, random_state=8)

# Train the Decision Tree model using the training set
dt_model.fit(X_train, y_train)

# Display the training result
st.write("Decision Tree model is trained successfully!")

# Create a Random Forest classification model with a fixed random state
rf_model = RandomForestClassifier(random_state=8)

# Train the Random Forest model using the training set
rf_model.fit(X_train, y_train)

# Display the training result
st.write("Random Forest model is trained successfully!")

# Create a Gradient Boosting classification model with a fixed random state
GradientBoost_model = GradientBoostingClassifier(random_state=8)

# Train the Gradient Boosting model using the training set
GradientBoost_model.fit(X_train, y_train)

# Display the training result
st.write("Gradient Boosting model is trained successfully!")


####################################################################
# PART 5: Model Predictions and Performance Evaluation
####################################################################

# Make predictions using the Decision Tree model
y_pred_dt = dt_model.predict(X_test)

# Calculate the accuracy of the Decision Tree model
dt_accuracy = accuracy_score(y_test, y_pred_dt)

# Make predictions using the Random Forest model
y_pred_rf = rf_model.predict(X_test)

# Calculate the accuracy of the Random Forest model
rf_accuracy = accuracy_score(y_test, y_pred_rf)

# Make predictions using the Gradient Boosting model
y_pred_gradientBoost = GradientBoost_model.predict(X_test)

# Calculate the accuracy of the Gradient Boosting model
gradientBoost_accuracy = accuracy_score(y_test, y_pred_gradientBoost)


# Calculate the weighted precision of each model
dt_precision = precision_score(y_test, y_pred_dt, average='weighted', zero_division=0)  # Decision Tree precision
rf_precision = precision_score(y_test, y_pred_rf, average='weighted', zero_division=0)  # Random Forest precision
gradientBoost_precision = precision_score(y_test, y_pred_gradientBoost, average='weighted', zero_division=0)  # Gradient Boosting precision

# Calculate the weighted F1 score of each model
dt_f1 = f1_score(y_test, y_pred_dt, average='weighted')  # Decision Tree F1 score
rf_f1 = f1_score(y_test, y_pred_rf, average='weighted')  # Random Forest F1 score
gradientBoost_f1 = f1_score(y_test, y_pred_gradientBoost, average='weighted')  # Gradient Boosting F1 score


####################################################################
# PART 6: Model Performance Comparison
####################################################################

# Display the model comparison section heading
st.subheader("Model Performance Comparison")

# Explain the model performance comparison
st.write("The following table compares the accuracy, weighted precision and weighted F1 scores of the three classification models.")

# Create a data dictionary containing the model performance results
data = {
    "Model": ["Decision Tree", "Random Forest", "Gradient Boosting"],  # Model names
    "Accuracy": [dt_accuracy, rf_accuracy, gradientBoost_accuracy],  # Accuracy scores
    "Precision": [dt_precision, rf_precision, gradientBoost_precision],  # Weighted precision scores
    "F1 Score": [dt_f1, rf_f1, gradientBoost_f1]  # Weighted F1 scores
}

# Create a DataFrame with the data dictionary
results_df = pd.DataFrame(data=data)

# Display the model performance comparison table
st.write(results_df)

# Explain the interpretation of the evaluation metrics
st.write("Higher accuracy, precision and F1 scores indicate better performance according to the respective evaluation metrics.")

# Display the confusion matrix section heading
st.subheader("Confusion Matrices")

# Explain the purpose of the confusion matrices
st.write("Rows represent actual wine quality categories, while columns represent predicted wine quality categories.")

# Define the wine quality categories
quality_labels = [3, 4, 5, 6, 7, 8, 9]

# Calculate the Decision Tree confusion matrix
con_matrix_dt = confusion_matrix(y_test, y_pred_dt, labels=quality_labels)

# Display the Decision Tree confusion matrix
st.write("Decision Tree")
st.write(pd.DataFrame(data=con_matrix_dt, index=quality_labels, columns=quality_labels))

# Calculate the Random Forest confusion matrix
con_matrix_rf = confusion_matrix(y_test, y_pred_rf, labels=quality_labels)

# Display the Random Forest confusion matrix
st.write("Random Forest")
st.write(pd.DataFrame(data=con_matrix_rf, index=quality_labels, columns=quality_labels))

# Calculate the Gradient Boosting confusion matrix
con_matrix_gradientBoost = confusion_matrix(y_test, y_pred_gradientBoost, labels=quality_labels)

# Display the Gradient Boosting confusion matrix
st.write("Gradient Boosting")
st.write(pd.DataFrame(data=con_matrix_gradientBoost, index=quality_labels, columns=quality_labels))

# Explain the limitations of the classification models
st.write("The confusion matrices help identify classification errors across different wine quality categories. Less frequent categories may be more difficult to predict due to class imbalance.")


####################################################################
# PART 7: Interactive Wine Quality Prediction
####################################################################

# Display the sidebar heading
st.sidebar.header("User Input Parameters")

# Define a function to let users select wine characteristics
def user_input_function():

   
    # Create sliders for the eleven wine characteristics
    fixed_acidity = st.sidebar.slider("Fixed Acidity", 3.8, 14.2, 6.8)  # Select fixed acidity
    volatile_acidity = st.sidebar.slider("Volatile Acidity", 0.08, 1.10, 0.26)  # Select volatile acidity
    citric_acid = st.sidebar.slider("Citric Acid", 0.0, 1.66, 0.32)  # Select citric acid
    residual_sugar = st.sidebar.slider("Residual Sugar", 0.6, 65.8, 5.2)  # Select residual sugar
    chlorides = st.sidebar.slider("Chlorides", 0.009, 0.346, 0.043, step=0.001, format="%.3f")  # Select chlorides with three decimal places
    free_sulfur_dioxide = st.sidebar.slider("Free Sulfur Dioxide", 2.0, 289.0, 34.0)  # Select free sulfur dioxide
    total_sulfur_dioxide = st.sidebar.slider("Total Sulfur Dioxide", 9.0, 440.0, 134.0)  # Select total sulfur dioxide
    density = st.sidebar.slider("Density", 0.9871, 1.0390, 0.9937, step=0.0001, format="%.4f")  # Select density with four decimal places
    pH = st.sidebar.slider("pH", 2.72, 3.82, 3.18)  # Select pH value
    sulphates = st.sidebar.slider("Sulphates", 0.22, 1.08, 0.47)  # Select sulphates
    alcohol = st.sidebar.slider("Alcohol", 8.0, 14.2, 10.4)  # Select alcohol content

    # Create a data dictionary containing the user's selected values
    data = {
        "fixed acidity": fixed_acidity,  # Store selected fixed acidity
        "volatile acidity": volatile_acidity,  # Store selected volatile acidity
        "citric acid": citric_acid,  # Store selected citric acid
        "residual sugar": residual_sugar,  # Store selected residual sugar
        "chlorides": chlorides,  # Store selected chlorides
        "free sulfur dioxide": free_sulfur_dioxide,  # Store selected free sulfur dioxide
        "total sulfur dioxide": total_sulfur_dioxide,  # Store selected total sulfur dioxide
        "density": density,  # Store selected density
        "pH": pH,  # Store selected pH value
        "sulphates": sulphates,  # Store selected sulphates
        "alcohol": alcohol  # Store selected alcohol content
    }

    # Create a DataFrame with the data dictionary
    feature = pd.DataFrame(data=data, index=[0])

    # Return the DataFrame containing the user's inputs
    return feature

# Call the function to create a DataFrame with the user's inputs
user_input = user_input_function()

# Display the interactive prediction section heading
st.subheader("Interactive Wine Quality Prediction")

# Display the selected wine characteristics
st.write("User's inputs are as follows:")
st.write(user_input)

# Make a prediction using the Decision Tree model
dt_prediction = dt_model.predict(user_input)

# Make a prediction using the Random Forest model
rf_prediction = rf_model.predict(user_input)

# Make a prediction using the Gradient Boosting model
gradientBoost_prediction = GradientBoost_model.predict(user_input)

# Display the prediction results heading
st.subheader("Predicted White Wine Quality")

# Display the predicted quality from each model
st.write("Decision Tree predicted quality:", dt_prediction[0])  # Display Decision Tree prediction
st.write("Random Forest predicted quality:", rf_prediction[0])  # Display Random Forest prediction
st.write("Gradient Boosting predicted quality:", gradientBoost_prediction[0])  # Display Gradient Boosting prediction

# Calculate the prediction probabilities of the three models
dt_prediction_prob = dt_model.predict_proba(user_input)  # Decision Tree probabilities
rf_prediction_prob = rf_model.predict_proba(user_input)  # Random Forest probabilities
gradientBoost_prediction_prob = GradientBoost_model.predict_proba(user_input)  # Gradient Boosting probabilities

# Display the prediction probability section heading
st.subheader("Prediction Probability")

# Display the Decision Tree prediction probabilities
st.write("Decision Tree")
dt_prob_df = pd.DataFrame(data=dt_prediction_prob, columns=dt_model.classes_)
st.write(dt_prob_df)

# Display the Random Forest prediction probabilities
st.write("Random Forest")
rf_prob_df = pd.DataFrame(data=rf_prediction_prob, columns=rf_model.classes_)
st.write(rf_prob_df)

# Display the Gradient Boosting prediction probabilities
st.write("Gradient Boosting")
gradientBoost_prob_df = pd.DataFrame(data=gradientBoost_prediction_prob, columns=GradientBoost_model.classes_)
st.write(gradientBoost_prob_df)

