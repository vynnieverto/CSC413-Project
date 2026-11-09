import pandas as pd

categories = ["_id", "Date", "Day", "Station", "Min Delay", "Min Gap", "Bound", "Line", "Vehicle"]

with open("TTC Subway Delay Data since 2025.json") as f:
    df = pd.read_json(f)

# print(df)

for col in categories:
    text = df[col].astype("string").str.strip()
    text = text.mask(text.eq(""), pd.NA)
    if col == "Day":
        # do something
        pass
    elif col != "Vehicle":
        text = text.str.upper().str.replace(r"\s+", " ", regex=True)

    df[col] = text

for col in ["Min Delay", "Min Gap"]:
    df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")