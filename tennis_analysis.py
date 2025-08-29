import codecademylib3_seaborn
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# Load and preview data
df = pd.read_csv('tennis_stats.csv')
print(df.head())

# Initial scatter plot
plt.scatter(df['Winnings'], df['BreakPointsOpportunities'], alpha=0.5)
plt.xlabel('Winnings')
plt.ylabel('Break Point Opportunities')
plt.title('Correlation between Break Point Opportunities and Winnings')
plt.show()

# Reusable function for regression and plotting
def run_regression(features, outcome, title=''):
    X_train, X_test, y_train, y_test = train_test_split(features, outcome, train_size=0.8)
    model = LinearRegression()
    model.fit(X_train, y_train)
    score = model.score(X_test, y_test)
    print(f'{title} Model R^2 score:', score)
    predictions = model.predict(X_test)
    plt.scatter(y_test, predictions, alpha=0.5)
    plt.title(title)
    plt.xlabel('Actual Winnings')
    plt.ylabel('Predicted Winnings')
    plt.show()

# Single feature regressions
single_features = [
    ('FirstServeReturnPointsWon', 'Single Feature: FirstServeReturnPointsWon'),
    ('FirstServe', 'Single Feature: FirstServe')
]

for feature_name, title in single_features:
    run_regression(df[[feature_name]], df[['Winnings']], title)

# Two feature regressions
two_feature_sets = [
    (['SecondServeReturnPointsWon'], 'Two Feature: SecondServeReturnPointsWon'),
    (['BreakPointsOpportunities', 'FirstServeReturnPointsWon'], 'Two Feature: BreakPointsOpportunities + FirstServeReturnPointsWon'),
    (['FirstServe', 'FirstServeReturnPointsWon'], 'Two Feature: FirstServe + FirstServeReturnPointsWon')
]

for feature_list, title in two_feature_sets:
    run_regression(df[feature_list], df[['Winnings']], title)

# Multiple feature regression
multi_features = [
    'FirstServe','FirstServePointsWon','FirstServeReturnPointsWon',
    'SecondServePointsWon','SecondServeReturnPointsWon','Aces',
    'BreakPointsConverted','BreakPointsFaced','BreakPointsOpportunities',
    'BreakPointsSaved','DoubleFaults','ReturnGamesPlayed','ReturnGamesWon',
    'ReturnPointsWon','ServiceGamesPlayed','ServiceGamesWon','TotalPointsWon',
    'TotalServicePointsWon'
]

run_regression(df[multi_features], df[['Winnings']], 'Multiple Feature Regression')
