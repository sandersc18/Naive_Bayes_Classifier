######################################################
#  Student Name: Corey Sanders
#  Student ID: 0189656
#  Course Code: CSCI 460 -- Fall 2025
#  Assignment Due Date: 10/14/25
#  GitHub Link: https://github.com/sandersc18/Naive_Bayes_Classifier
######################################################

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, f1_score
import matplotlib.pyplot as plt
import warnings

# Get rid of annoying warnings, makes the output look cleaner
warnings.filterwarnings('ignore')

# --- Task I: Data Download and Preparation ---

print("--- Task I: Data Loading and Preparation ---")

# Load the bank data. The assignment said to replace semicolons with commas,
# so I'm telling pandas to use a comma as the separator.
try:
    df = pd.read_csv('bank-full.csv', sep=',')
    print("Dataset 'bank-full.csv' loaded successfully.")
except FileNotFoundError:
    print("Error: 'bank-full.csv' not found. Make sure it's in the same folder as the script.")
    exit()

# This is a big dictionary to turn all the text categories into numbers the model can understand.
categorical_cols = {
    'job': {'admin.': 0, 'blue-collar': 1, 'entrepreneur': 2, 'housemaid': 3, 'management': 4, 'retired': 5, 'self-employed': 6, 'services': 7, 'student': 8, 'technician': 9, 'unemployed': 10, 'unknown': 11},
    'marital': {'divorced': 0, 'married': 1, 'single': 2, 'unknown': 3},
    # Had to fix this 'education' mapping to match the actual CSV file.
    'education': {'primary': 0, 'secondary': 1, 'tertiary': 2, 'unknown': 3},
    'default': {'no': 0, 'yes': 1, 'unknown': 2},
    'housing': {'no': 0, 'yes': 1, 'unknown': 2},
    'loan': {'no': 0, 'yes': 1, 'unknown': 2},
    'contact': {'cellular': 0, 'telephone': 1},
    'month': {'jan': 0, 'feb': 1, 'mar': 2, 'apr': 3, 'may': 4, 'jun': 5, 'jul': 6, 'aug': 7, 'sep': 8, 'oct': 9, 'nov': 10, 'dec': 11},
    # IMPORTANT FIX: Added 'unknown' here. Before, it was deleting a ton of rows.
    'poutcome': {'failure': 0, 'nonexistent': 1, 'success': 2, 'unknown': 3},
    'y': {'no': 0, 'yes': 1} # This is the column we're trying to predict ('yes' or 'no').
}

# Loop through all the columns I defined above and apply the mapping.
for col, mapping in categorical_cols.items():
    df[col] = df[col].map(mapping)

print("Categorical variables mapped to integers.")

# Get rid of any rows that have missing data (NA values) after the mapping.
# The .dropna() method takes care of this.
original_rows = len(df)
df.dropna(inplace=True)
print(f"Removed {original_rows - len(df)} rows with NA values.")

# X is all the data except the 'y' column, and y is just the 'y' column.
X = df.drop('y', axis=1)
y = df['y']

print("Data preparation complete. X and y are set.\n")

# --- This function runs the whole experiment so I don't have to copy-paste code ---

def run_experiment(X_data, y_data, train_size, num_iterations=10):
    """
    This thing runs the Naive Bayes test for any train/test split I give it.
    It runs it 10 times to get a good average.

    What it needs:
        X_data: The feature columns.
        y_data: The target column ('y').
        train_size: What percentage of data to use for training (like 0.7 for 70%).
        num_iterations: How many times to run it (default is 10).

    What it gives back:
        A bunch of stuff: the list of accuracies, list of f1-scores,
        and the mean and standard deviation for both.
    """
    accuracies = []
    f1_scores = []
    test_size = 1.0 - train_size

    for i in range(num_iterations):
        # Split the data. Stratify makes sure the train and test sets have a similar mix of 'yes' and 'no' answers.
        # Using 'i' as the random_state so each loop is a different random split.
        X_train, X_test, y_train, y_test = train_test_split(
            X_data, y_data, test_size=test_size, stratify=y_data, random_state=i
        )

        # Create the Naive Bayes model and train it.
        model = GaussianNB()
        model.fit(X_train, y_train)

        # Use the trained model to make predictions on the test data.
        y_pred = model.predict(X_test)

        # See how well the model did.
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="weighted")

        accuracies.append(accuracy)
        f1_scores.append(f1)

    # Do the math for the average and standard deviation.
    mean_accuracy = np.mean(accuracies)
    std_accuracy = np.std(accuracies)
    mean_f1 = np.mean(f1_scores)
    std_f1 = np.std(f1_scores)

    return accuracies, f1_scores, mean_accuracy, std_accuracy, mean_f1, std_f1


# --- Task II: Run the model with the 70/30 split ---

print("--- Task II: Naive Bayes Model with 70% Training Data ---")

accuracies_70, f1_scores_70, mean_acc_70, std_acc_70, mean_f1_70, std_f1_70 = run_experiment(X, y, 0.7)

# Print out a nice table with the results for Task II.
print("Results over 10 trials for 70/30 split:")
print("-" * 50)
print(f"{'Trial':<10}{'Accuracy':<20}{'F1-Score':<20}")
print("-" * 50)
for i in range(10):
    print(f"{i+1:<10}{accuracies_70[i]:<20.4f}{f1_scores_70[i]:<20.4f}")
print("-" * 50)
print("Summary for 70/30 Split:")
print(f"Mean Accuracy: {mean_acc_70:.4f}")
print(f"Std Dev Accuracy: {std_acc_70:.4f}")
print(f"Mean F1-Score: {mean_f1_70:.4f}")
print(f"Std Dev F1-Score: {std_f1_70:.4f}\n")


# --- Task III: See how changing the training size affects performance ---

print("--- Task III: Impact of Training Data Size on Performance ---")

# These are the different training percentages I need to test for the assignment.
train_percentages = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
results = []

for percent in train_percentages:
    print(f"Running experiment with {int(percent*100)}% training data...")
    _, _, mean_acc, std_acc, mean_f1, std_f1 = run_experiment(X, y, percent)
    results.append({
        'train_size': int(percent * 100),
        'mean_accuracy': mean_acc,
        'std_accuracy': std_acc,
        'mean_f1': mean_f1,
        'std_f1': std_f1
    })

# Print out the summary table for Task III.
print("\nSummary Table for Increasing Training Data Size:")
print("-" * 80)
print(f"{'Train Size (%)':<20}{'Mean Accuracy':<20}{'Std Dev Acc':<20}{'Mean F1-Score':<20}")
print("-" * 80)
for res in results:
    print(f"{res['train_size']:<20}{res['mean_accuracy']:<20.4f}{res['std_accuracy']:<20.4f}{res['mean_f1']:<20.4f}")
print("-" * 80)

# Make the plots for the report and save them to a file.
train_sizes = [r['train_size'] for r in results]
mean_accuracies = [r['mean_accuracy'] for r in results]
std_accuracies = [r['std_accuracy'] for r in results]
mean_f1s = [r['mean_f1'] for r in results]

plt.figure(figsize=(12, 6))
plt.style.use('seaborn-v0_8-whitegrid')

# First plot: Accuracy.
plt.subplot(1, 2, 1)
plt.errorbar(train_sizes, mean_accuracies, yerr=std_accuracies, fmt='-o', capsize=5, color='b', ecolor='lightblue', label='Mean Accuracy')
plt.title('Model Accuracy vs. Training Data Size')
plt.xlabel('Training Data Size (%)')
plt.ylabel('Accuracy')
plt.xticks(train_sizes)
plt.ylim(0.7, 1.0) # Zoom in on the y-axis so the changes are easier to see.
plt.legend()

# Second plot: F1-Score.
plt.subplot(1, 2, 2)
plt.errorbar(train_sizes, mean_f1s, yerr=[r['std_f1'] for r in results], fmt='-o', capsize=5, color='r', ecolor='lightcoral', label='Mean F1-Score')
plt.title('Model F1-Score vs. Training Data Size')
plt.xlabel('Training Data Size (%)')
plt.ylabel('F1-Score')
plt.xticks(train_sizes)
plt.ylim(0.7, 1.0) # Zoom in on the y-axis here too.
plt.legend()

plt.tight_layout()
plt.savefig('performance_plot.png')
print("\nPlot saved as 'performance_plot.png'.")

print("\nAssignment script finished.")

