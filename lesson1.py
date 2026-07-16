from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score
#LOADING THE DATASET
iris=datasets.load_iris()
#from dataset information we have two keys,namely data,target 
#so we assign define which keysnholds the features values and the labels values
features=iris.data
labels=iris.target
#split the dataset into training and testing data
features_train,features_test,labels_train,labels_test=train_test_split(features,labels,test_size=0.5)
#call on the algoritm/classifier
my_classifier=KNeighborsClassifier()
#enter the training data
my_classifier.fit(features_train,labels_train)
#define the variable for predictions on test data
predictions=my_classifier.predict(features_test)
#determine the accuracy of the model
accuracy=accuracy_score(labels_test,predictions)


#testintesting
iris_sample=[[7.3,2.9,6.0,1.8]]
iris_prediction=my_classifier.predict(iris_sample)

if iris_prediction==2:
    print("The iris sample is predicted to be of species: Virginica")
elif iris_prediction==1:
    print("The iris sample is predicted to be of species: Versicolor")  
else:
    print("The iris sample is predicted to be of species: Setosa")
