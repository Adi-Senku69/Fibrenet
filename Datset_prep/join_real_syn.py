import pandas as pd

df1 = pd.read_csv("data.csv")
df2 = pd.read_csv("synthetic_data.csv")

df1["Authenticity"] = [0]*len(df1["Density"])
df2["Authenticity"] = [1]*len(df2["Density"])

df3 = pd.concat([df1, df2], axis=0, ignore_index=True)
col = df3.pop("Authenticity")
df3.insert(0, col.name, col)
df3.to_csv("combined.csv", index=False)