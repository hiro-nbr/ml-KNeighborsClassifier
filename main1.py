from sklearn.datasets import load_iris
df = load_iris(as_frame=True).frame
x = df.drop(columns=["target"])
y = df["target"]
from sklearn.model_selection import train_test_split
x_train , x_test , y_train , y_test = train_test_split(x,y,train_size=0.6)
from sklearn.preprocessing import StandardScaler
s = StandardScaler()
x_train_scaled =  s.fit_transform(x_train)
x_test_scaled = s.transform(x_test)
from sklearn.neighbors import KNeighborsClassifier
model = KNeighborsClassifier(n_neighbors=13)
model.fit(x_train_scaled,y_train)
y_pred = model.predict(x_test_scaled)
y_test
from sklearn.metrics import accuracy_score
acc = accuracy_score(y_pred,y_test)
import matplotlib.pyplot as plt
import seaborn as sns
plt.figure(figsize=(6,7))
#correlation == همبستگی
sns.heatmap(df.corr(),annot=True,cmap="crest",center=0)
plt.title("data columns correlation")
plt.show()
