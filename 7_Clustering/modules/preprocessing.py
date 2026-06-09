
from modules.imports import pd

train = pd.read_json('data/train.json')
test = pd.read_json('data/test.json')
train = train.drop(columns='interest_level')

data = pd.concat([train, test], axis=0, ignore_index=True)
features = pd.Series([elem.strip() for string in data.features for elem in string ])
names = features.value_counts().head(20)
keys = names.index.tolist()

cols = {f"has_{k}": data.features.map(lambda string, t_k=k: t_k in string).astype("int8") for k in keys}
new_features = pd.DataFrame()
new_features = new_features.assign(**cols)

df = pd.concat([data.drop(columns='features'), new_features], axis=1)
df = df.select_dtypes(include="number")
l, r = df.longitude.quantile([0.05, 0.95])
df = df.loc[(df.longitude>=l)&(df.longitude<=r)]
df = df.dropna()
df.info()