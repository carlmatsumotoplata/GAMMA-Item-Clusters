from sklearn.preprocessing import StandardScaler
import pandas as pd
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
import matplotlib.pyplot as plt
import numpy as np


def reliability_parse(value):
    return float(value.rstrip("%"))


rawGunCSV = pd.read_csv(
    "data/Weapons Database - 250719_weapons.csv",
    converters={"Reliability": reliability_parse},
)  # read csv file into a pandas dataframe

rawBulletCSV = pd.read_csv(
    "data/Weapons Database - 250519_ammostats_weapon_families.csv"
)

scaler = StandardScaler()

gunBulletMerge = rawGunCSV.merge(
    rawBulletCSV,
    left_on="Ammo Type",
    right_on="Ammo Family",
    how="left",
    validate="many_to_many",
)


# print(gunBulletMerge.size().describe())
# fix references to new df with merged data

features = [
    "Accuracy",
    "Handling",
    "Base Damage",
    "Fire Rate",
    "Mag Size",
    "Max Range (m)",
    "Muzzle Velocity (m/s)",
    "Reliability",
    "Recoil Control",
    "AP",
]

gunBulletMerge.to_excel("DQCheck/dqcheck.xlsx")

gunBulletMergeClean = (
    gunBulletMerge.dropna(subset=["AP"])
    .loc[(gunBulletMerge["Obtainable in GAMMA"] == "Yes")]
    .copy()
)
gunDataArray = gunBulletMergeClean[features].to_numpy()  # turns dataframe into array

scaled_data = scaler.fit_transform(gunDataArray)

weights = np.ones(len(features))
weights[features.index("AP")] = 2.0

scaled_data_weighted = scaled_data * weights


temp = linkage(scaled_data_weighted, method="ward")

dn = dendrogram(temp, color_threshold=18)
labels = fcluster(temp, t=18, criterion="distance")
# pandas will choose to make a copy or modify original, no guarantee unless you specify with copy


gunBulletMergeClean["clusters"] = labels

gunBulletMergeClean.to_parquet("Data/output.parquet")

plt.show()

print("done")
