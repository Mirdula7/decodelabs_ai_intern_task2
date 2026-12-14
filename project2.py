from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

flower_data = load_iris()

features = flower_data.data
labels = flower_data.target

x_train, x_test, y_train, y_test = train_test_split(
	features,
	labels,
	test_size=0.2,
	random_state=42
)

normalizer = StandardScaler()

x_train = normalizer.fit_transform(x_train)
x_test = normalizer.transform(x_test)

classifier = KNeighborsClassifier(n_neighbors=5)

classifier.fit(x_train, y_train)

results = classifier.predict(x_test)

print("Actual Values:")
print(y_test)

print("\nPredicted Values:")
print(results)

print("\nModel Accuracy:")
print(f"{accuracy_score(y_test, results) * 100:.2f}%")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, results))

print("\nDetailed Report:")
print(classification_report(
	y_test,
	results,
	target_names=flower_data.target_names
))

sample_flower = [[5.1, 3.5, 1.4, 0.2]]

sample_flower = normalizer.transform(sample_flower)

prediction = classifier.predict(sample_flower)

print("\nCustom Flower Prediction:")
print(flower_data.target_names[prediction[0]])