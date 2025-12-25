from sklearn.preprocessing import StandardScaler
import pandas as pd
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.cluster import hierarchy
from scipy.spatial.distance import pdist
import matplotlib.pyplot as plt



def reliability_parse(value):
    return float(value.rstrip("%"))

rawGunCSV = pd.read_csv(
    "data/Weapons Database - 250719_weapons.csv", converters={"Reliability": reliability_parse}
)  # read csv file into a pandas dataframe

rawBulletCSV = pd.read_csv("data/Weapons Database - 250519_ammostats_weapon_families.csv")

scaler=StandardScaler()

gunBulletMerge=rawGunCSV.merge(
    rawBulletCSV,
    left_on="Ammo Type",
    right_on="Ammo Family",
    how="left",
    validate="many_to_many"
)


#print(gunBulletMerge.size().describe())
#fix references to new df with merged data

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
]

gunDataArray = rawGunCSV[features].to_numpy()  # turns dataframe into array

scaled_data = scaler.fit_transform(gunDataArray)


temp = linkage(scaled_data, method="ward")

dn = dendrogram(temp)

plt.show()
print('done')

gunDataArray.merge()