import pandas as pd
from pathlib import Path
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
import numpy as np

# -----------------------------
# 1. Load the CSV file
# -----------------------------

BASE_DIR = Path(__file__).parent
csv_path = BASE_DIR / "teams.csv"

teams = pd.read_csv(csv_path)

teams = teams[[
    "team",
    "country",
    "year",
    "athletes",
    "age",
    "prev_medals",
    "medals"
]]

# -----------------------------
# 2. Explore the data
# -----------------------------

print("Correlation with medals:")
print(teams.corr(numeric_only=True)["medals"])

sns.lmplot(
    x="athletes",
    y="medals",
    data=teams,
    fit_reg=True,
    ci=None
)
plt.show()

sns.lmplot(
    x="age",
    y="medals",
    data=teams,
    fit_reg=True,
    ci=None
)
plt.show()

teams.plot.hist(y="medals")
plt.show()

print("Rows with missing values:")
print(teams[teams.isnull().any(axis=1)])

# Remove missing values
teams = teams.dropna()

# -----------------------------
# 3. Split data into train/test
# -----------------------------

train = teams[teams["year"] < 2012].copy()
test = teams[teams["year"] >= 2012].copy()

print("Train shape:", train.shape)
print("Test shape:", test.shape)

# -----------------------------
# 4. Train the model
# -----------------------------

reg = LinearRegression()

predictors = ["athletes", "prev_medals"]
target = "medals"

reg.fit(train[predictors], train[target])

# -----------------------------
# 5. Make predictions
# -----------------------------

predictions = reg.predict(test[predictors])

test["predictions"] = predictions

# Medal predictions cannot be negative
test.loc[test["predictions"] < 0, "predictions"] = 0

# Round because medals are whole numbers
test["predictions"] = test["predictions"].round()

# -----------------------------
# 6. Evaluate the model
# -----------------------------

error = mean_absolute_error(test[target], test["predictions"])

print("Mean Absolute Error:")
print(error)

print("Medals description:")
print(teams.describe()["medals"])

print("USA predictions:")
print(test[test["team"] == "USA"])

print("India predictions:")
print(test[test["team"] == "IND"])

# -----------------------------
# 7. Error by team
# -----------------------------

errors = (test[target] - test["predictions"]).abs()

error_by_team = errors.groupby(test["team"]).mean()
medals_by_team = test[target].groupby(test["team"]).mean()

error_ratio = error_by_team / medals_by_team

# Remove null and infinite values
error_ratio = error_ratio[~pd.isnull(error_ratio)]
error_ratio = error_ratio[np.isfinite(error_ratio)]

print("Error ratio by team:")
print(error_ratio.sort_values())

error_ratio.plot.hist()
plt.show()

print("Cleaned teams preview:")
print(teams.head())