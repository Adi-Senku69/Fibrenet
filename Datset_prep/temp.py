import pandas as pd

df = pd.read_csv("8.csv")
df["CA Concentration (%)"] = (df["CA Concentration (%)"]/128*100).astype('float')
print(df.head)
df.to_csv("8.csv", index=False)