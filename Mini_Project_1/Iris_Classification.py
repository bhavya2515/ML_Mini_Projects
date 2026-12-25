from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

iris = load_iris()
X = iris.data
y = iris.target
target_names = iris.target_names

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42,stratify = y)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.fit_transform(X_test)

k = 5
knn = KNeighborsClassifier(n_neighbors = k)
knn.fit(X_train, y_train)

y_pred = knn.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print(f"\nAccuracy Score of KNN model (k={k}) : {accuracy * 100:.2f}%")

print("\n-----Prediction Results-----")
for i in range(len(y_test)):
    actual = target_names[y_test[i]]
    predicted = target_names[y_pred[i]]

    if y_test[i] == y_pred[i]:
        print(f"Correct: Predicted = {predicted}, Actual = {actual}")
    else:
        print(f"Wrong: Predicted = {predicted}, Actual = {actual}")