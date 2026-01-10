import pandas as pd

train_df = pd.read_csv("dataset/train.csv")
test_df  = pd.read_csv("dataset/test.csv")

print("Train shape:", train_df.shape)
print("Test shape:", test_df.shape)

print("Train columns:", train_df.columns.tolist())
print("Test columns:", test_df.columns.tolist())

train_df.head()

# Check missing values
print(train_df.isnull().sum())
print(test_df.isnull().sum())

# Check label distribution (train only)
if "label" in train_df.columns:
    print(train_df["label"].value_counts())

train_df["char_len"] = train_df["text"].astype(str).apply(len)
train_df["word_len"] = train_df["text"].astype(str).apply(lambda x: len(x.split()))

train_df[["char_len", "word_len"]].describe()
