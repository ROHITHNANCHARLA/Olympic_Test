import joblib, json, sqlite3, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
DB='olympics.db'
conn=sqlite3.connect(DB)
df = pd.read_sql_query('SELECT * FROM country_year', conn)
conn.close()
df = df.sort_values(['country','year']).copy()
df['lag1'] = df.groupby('country')['medal_count'].shift(1).fillna(0)
df['lag2'] = df.groupby('country')['medal_count'].shift(2).fillna(0)
df['lag3'] = df.groupby('country')['medal_count'].shift(3).fillna(0)
features=['year','lag1','lag2','lag3']
X = df[features].copy(); y = df['medal_count'].astype(float)
mask = y.notna(); X=X[mask]; y=y[mask]
pipe = Pipeline([('imp', SimpleImputer(strategy='median')),('sc', StandardScaler()),('rf', RandomForestRegressor(n_estimators=200, random_state=42,n_jobs=-1))])
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)
pipe.fit(X_train,y_train)
joblib.dump(pipe,'model_olympics.pkl')
json.dump(X.columns.tolist(), open('feature_columns.json','w'), indent=2)
print('Trained and saved model_olympics.pkl')
