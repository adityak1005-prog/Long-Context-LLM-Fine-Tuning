import pandas as pd

# Load datasets
train_df = pd.read_csv("dataset/train.csv")
test_df  = pd.read_csv("dataset/test.csv")

print("Train shape:", train_df.shape)
print("Test shape :", test_df.shape)
print(train_df.columns)

# Ensure text columns are strings
for col in ["content", "caption"]:
    train_df[col] = train_df[col].fillna("").astype(str)
    test_df[col]  = test_df[col].fillna("").astype(str)

# Build helper query (caption + backstory)
def build_query(row):
    if row["caption"].strip():
        return row["caption"] + ". " + row["content"]
    return row["content"]

train_df["query_text"] = train_df.apply(build_query, axis=1)
test_df["query_text"]  = test_df.apply(build_query, axis=1)

# (Optional) quick sanity check
print(train_df[["content", "caption", "query_text"]].head())
