import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Improve plot style
sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (12, 7)

# expected file name from Kaggle dataset
FILENAME = "US_Accidents.csv"

import os

if not os.path.exists(FILENAME):
    # create a tiny sample dataset for demonstration
    sample = pd.DataFrame({
        "Start_Time": ["2020-01-01 08:00:00", "2020-01-02 18:30:00", "2020-01-03 23:15:00"],
        "End_Time": ["2020-01-01 09:00:00", "2020-01-02 19:00:00", "2020-01-03 23:45:00"],
        "Start_Lat": [40.7128, 34.0522, 41.8781],
        "Start_Lng": [-74.0060, -118.2437, -87.6298],
        "Severity": [2, 3, 1],
        "Weather_Condition": ["Clear", "Rain", "Snow"],
        "Road_Condition": ["Dry", "Dry", "Wet"],
    })
    sample.to_csv(FILENAME, index=False)
    print(f"Sample dataset '{FILENAME}' created ({sample.shape[0]} rows).\n")

try:
    df = pd.read_csv(FILENAME)
except FileNotFoundError:
    print(f"Error: '{FILENAME}' not found in the current directory.")
    print("Please download the US Accidents dataset from Kaggle and save it as this file.")
    exit()

# show basic info
print("Rows, columns:", df.shape)
print(df.columns.tolist())
print(df.head())

# --- Preprocessing -------------------------------------------------
# convert time columns to datetime if present
for col in ["Start_Time", "End_Time"]:
    if col in df.columns:
        df[col] = pd.to_datetime(df[col])

# create hour of day
if "Start_Time" in df.columns:
    df["hour"] = df["Start_Time"].dt.hour

# --- Analysis ------------------------------------------------------
# 1. Accidents by hour
if "hour" in df.columns:
    plt.figure()
    sns.countplot(x="hour", data=df, color="steelblue")
    plt.title("Accidents by Hour of Day")
    plt.xlabel("Hour")
    plt.ylabel("Number of Accidents")
    plt.tight_layout()
    plt.show()

# 2. Road and weather conditions
for col in ["Weather_Condition", "Road_Condition"]:
    if col in df.columns:
        top = df[col].value_counts().nlargest(10)
        plt.figure()
        sns.barplot(x=top.values, y=top.index, palette="viridis")
        plt.title(f"Top 10 {col.replace('_',' ')}")
        plt.xlabel("Count")
        plt.ylabel(col.replace('_',' '))
        plt.tight_layout()
        plt.show()

# 3. Accident hotspots (latitude/longitude scatter)
if "Start_Lat" in df.columns and "Start_Lng" in df.columns:
    plt.figure(figsize=(10,8))
    plt.scatter(df["Start_Lng"], df["Start_Lat"],
                s=1, alpha=0.3, c=df.get("Severity", "gray"))
    plt.title("Accident Locations (latitude/longitude)")
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.tight_layout()
    plt.show()

# 4. Severity vs weather
if "Severity" in df.columns and "Weather_Condition" in df.columns:
    plt.figure()
    sns.boxplot(x="Severity", y="Weather_Condition", data=df,
                order=df.groupby("Weather_Condition")["Severity"].median().sort_values().index,
                palette="coolwarm")
    plt.title("Severity by Weather Condition")
    plt.xlabel("Severity")
    plt.ylabel("Weather Condition")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

print("Analysis complete.")
