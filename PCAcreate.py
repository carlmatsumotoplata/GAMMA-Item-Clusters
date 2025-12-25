import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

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

# Load data
df_model = pd.read_parquet("Data/output.parquet")
X = df_model[features].to_numpy()

# Scale (must match clustering logic)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Fit PCA
pca = PCA(n_components=2)
X_2d = pca.fit_transform(X_scaled)

# Loadings
loadings = pd.DataFrame(
    pca.components_.T,
    index=features,
    columns=["PC1", "PC2"]
)

print("PC1 dominance:")
print(loadings.sort_values("PC1", key=abs, ascending=False))

print("\nPC2 dominance:")
print(loadings.sort_values("PC2", key=abs, ascending=False))

outlier = df_model.loc[df_model["Name_x"] == "Thales EF88", features]
print("\nef88",outlier)

cluster_means = df_model.groupby("clusters")[features].mean()
print("\nclustermeans")
print(cluster_means)

# Variance explained
print("\nExplained variance ratio:")
print(pca.explained_variance_ratio_)