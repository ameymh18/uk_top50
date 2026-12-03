import re
import pandas as pd

def load_clean(path="Atlantic_United_Kingdom.csv"):
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"], format="%d-%m-%Y")
    df = df.drop_duplicates()                                   # exact duplicates
    df = df.drop_duplicates(["date", "position"], keep="first") # 1-Mar-2025 had 100 rows
    df["artist"] = df["artist"].str.strip()
    df["song"] = df["song"].str.strip()
    df["is_explicit"] = df["is_explicit"].astype(bool)
    df["artist_list"] = df["artist"].apply(
        lambda s: [a.strip() for a in re.split(r"\s*(?:&|,)\s*", s) if a.strip()])
    df["num_artists"] = df["artist_list"].str.len()
    df["is_collab"] = df["num_artists"] > 1
    df["duration_min"] = df["duration_ms"] / 60000
    df["rank_group"] = pd.cut(df["position"], [0, 10, 25, 50],
                              labels=["Top 10", "11-25", "26-50"])
    df["duration_bucket"] = pd.cut(df["duration_min"], [0, 3, 4, 100],
                                   labels=["Short (<3 min)", "Medium (3-4)", "Long (>4)"])
    df["tracks_bucket"] = pd.cut(df["total_tracks"], [0, 1, 5, 12, 20, 500],
                                 labels=["1", "2-5", "6-12", "13-20", "20+"])
    return df

def exploded(df):
    return df.explode("artist_list").rename(columns={"artist_list": "artist_single"})

if __name__ == "__main__":
    d = load_clean()
    print(d.shape, d.groupby("date").size().value_counts().to_dict())
    d.drop(columns=["artist_list"]).to_csv("clean_uk_top50.csv", index=False)
