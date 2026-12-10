import pandas as pd
import numpy as np

df = pd.read_csv("Airbnb_Open_Data.csv", low_memory=False)

df.columns = (
    df.columns.str.strip()
    .str.lower()
    .str.replace(r"[\s\-]+", "_", regex=True)
)

df = df.drop(columns=["license", "house_rules"])

df = df.drop_duplicates(subset="id", keep="first")

for col in ["price", "service_fee"]:
    df[col] = pd.to_numeric(
        df[col].astype("string").str.replace(r"[\$,\s]", "", regex=True),
        errors="coerce",
    )

text_cols = df.select_dtypes(include=["object", "string"]).columns
for col in text_cols:
    df[col] = df[col].astype("string").str.strip().replace("", pd.NA)

df["neighbourhood_group"] = (
    df["neighbourhood_group"]
    .str.lower()
    .replace({"brookln": "brooklyn", "manhatan": "manhattan"})
    .str.title()
)

df["host_identity_verified"] = df["host_identity_verified"].str.lower()
df["cancellation_policy"] = df["cancellation_policy"].str.lower()
df["room_type"] = df["room_type"].str.strip()

df["instant_bookable"] = (
    df["instant_bookable"]
    .astype("string")
    .str.lower()
    .map({"true": True, "false": False})
    .astype("boolean")
)

df["last_review"] = pd.to_datetime(df["last_review"], format="%m/%d/%Y", errors="coerce")

df["country"] = df["country"].fillna("United States")
df["country_code"] = df["country_code"].fillna("US")

df["minimum_nights"] = df["minimum_nights"].abs()
df.loc[df["minimum_nights"] == 0, "minimum_nights"] = np.nan
df.loc[df["minimum_nights"] > 365, "minimum_nights"] = np.nan

df.loc[(df["availability_365"] < 0) | (df["availability_365"] > 365), "availability_365"] = np.nan

df = df.dropna(subset=["lat", "long", "price", "neighbourhood_group"])

df["service_fee"] = df["service_fee"].fillna((df["price"] * 0.2).round())
df["reviews_per_month"] = df["reviews_per_month"].fillna(0)
df["number_of_reviews"] = df["number_of_reviews"].fillna(0)

df["host_name"] = df["host_name"].fillna("Unknown")
df["name"] = df["name"].fillna("Unknown")
df["host_identity_verified"] = df["host_identity_verified"].fillna("unconfirmed")
df["cancellation_policy"] = df["cancellation_policy"].fillna(df["cancellation_policy"].mode().iloc[0])
df["instant_bookable"] = df["instant_bookable"].fillna(False)

for col in ["minimum_nights", "availability_365", "calculated_host_listings_count", "review_rate_number", "construction_year"]:
    df[col] = df[col].fillna(df[col].median())

df["neighbourhood"] = df["neighbourhood"].fillna("Unknown")

int_cols = [
    "number_of_reviews",
    "minimum_nights",
    "availability_365",
    "calculated_host_listings_count",
    "review_rate_number",
    "construction_year",
    "price",
    "service_fee",
]
df[int_cols] = df[int_cols].round().astype("int64")

categorical = [
    "host_identity_verified",
    "neighbourhood_group",
    "neighbourhood",
    "room_type",
    "cancellation_policy",
    "country",
    "country_code",
]
df[categorical] = df[categorical].astype("category")

df = df.reset_index(drop=True)

df.to_csv("Airbnb_Open_Data_cleaned.csv", index=False)

print(df.shape)
print(df.isna().sum())
