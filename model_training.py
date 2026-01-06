import pandas as pd
import xgboost as xgb
from sklearn.preprocessing import OrdinalEncoder

# 1. Load & Prep
df = pd.read_csv("honse/main_dataset_v1.csv")
# Ensure date is datetime for splitting
df["race_date"] = pd.to_datetime(df["race_date"])

# 2. Define Features
features = [
    "distance", "track", "course", "going", 
    "race_class", "race_location", 
    "draw", "actual_weight", "rating", "field_size"
]
cat_cols = ["track", "course", "going", "race_class", "race_location"]


# Fill empty spots so they aren't 'NaN' floats
df[cat_cols] = df[cat_cols].fillna("Unknown")

# Force text format
df[cat_cols] = df[cat_cols].astype(str)

# Encoder setup (Global to handle unseen labels in inference)
encoder = OrdinalEncoder(handle_unknown='use_encoded_value', unknown_value=-1)
df[cat_cols] = encoder.fit_transform(df[cat_cols])

# Time Split (Train on past, Test on recent)
split_date = df["race_date"].quantile(0.8)
train_df = df[df["race_date"] <= split_date]
test_df = df[df["race_date"] > split_date]

# Grouping for LTR
X_train = train_df[features]
y_train = train_df["label"]
groups_train = train_df.groupby("race_key").size().to_numpy()

X_test = test_df[features]
y_test = test_df["label"]
groups_test = test_df.groupby("race_key").size().to_numpy()

# Train Model
model = xgb.XGBRanker(
    tree_method="hist",
    objective="rank:ndcg",
    eval_metric="ndcg@3",
    learning_rate=0.05,
    n_estimators=300,
    early_stopping_rounds=20
)

model.fit(
    X_train, y_train,
    group=groups_train,
    eval_set=[(X_test, y_test)],
    eval_group=[groups_test],
    verbose=False
)

print("Model Trained.")