import pandas as pd
import os

DATA_FOLDER = "honse"
OUTPUT_FILE = "main_dataset_v1.csv"


# ---- schema ----
perf_cols = [
    "race_id",
    "horse_id",
    "final_placing",
    "distance",
    "track",
    "course",
    "going",
    "race_class",
    "race_location",
    "race_date",
    "race_no",
    "draw",
    "actual_weight",
    "rating",
    "length_behind_winner",
    "finish_time",
    "race_country",
]

# ---- load backbone ----
df = (pd.read_csv(os.path.join(DATA_FOLDER, "performances.csv"),
        usecols=perf_cols,)
    .dropna(subset=["race_id", "horse_id", "final_placing"])
    .query("final_placing > 0"))

# sort dates
df["race_date"] = pd.to_datetime(df["race_date"]).dt.date

# defining the race key
df["race_key"] = (
    df["race_date"].astype(str)
    + "_"
    + df["race_country"].astype(str)
    + "_"
    + df["track"].astype(str)
    + "_"
    + df["race_location"].astype(str)
    + "_"
    + df["race_no"].astype(str)
)



# ---- derive field size from existing columns ----
df["field_size"] = df.groupby("race_key")["horse_id"].transform("size")

# ---- drop non-rankable races ----
df = df[df["field_size"] > 1].copy()

# ---- derive relative rank from cleaned data which are seperate from final placements that already exist ----
df["rank_in_race"] = (
    df.groupby("race_key")["final_placing"]
      .rank(method="first", ascending=True)
)

# ---- LTR label (relative order) ----
df["label"] = df["field_size"] - df["rank_in_race"]

# ---- final column order (explicit, frozen) ----
final_cols = [
    "race_key",
    "horse_id",

    # race context
    "race_date",
    "distance",
    "track",
    "course",
    "going",
    "race_class",
    "race_location",

    # horse execution
    "draw",
    "actual_weight",
    "rating",
    "length_behind_winner",
    "finish_time",

    # LTR
    "field_size",
    "label",
]

df = df[final_cols]

# ---- sort to keep races contiguous ----
df = df.sort_values(by=["race_key", "horse_id"])

# ---- save v1 ----
df.to_csv(
    os.path.join(DATA_FOLDER, "main_dataset_v1.csv"),
    index=False,
)