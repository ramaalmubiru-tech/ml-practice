import keras

from keras.datasets import mnist
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
(features_train, labels_train), (features_test, labels_test) = mnist.load_data()
pixel_width=28
pixel_length=28
batch_size=32
epochs=10
# Reshape the data to fit the model
features_train=features_train.reshape(features_train.shape[0],pixel_width,pixel_length,1)
features_test=features_test.reshape(features_test.shape[0],pixel_width,pixel_length,1)


#tell the model the shape of the input data
input_shape=(pixel_width,pixel_length,1)
# Convert the data type to float32

features_train=features_train.astype('float32')
features_test=features_test.astype('float32')


# Normalize the pixel values to be between 0 and 1
#this is done to ensure that the input data is on a similar scale, which can help improve the performance of the model. Normalizing the pixel values to be between 0 and 1 can also help prevent issues with numerical stability during training.
features_train/=255
features_test/=255
# Convert the labels to one-hot encoding
#one-hot encoding is a technique used to represent categorical data as binary vectors. 
# In this case, the labels for the MNIST dataset are integers representing the digits 0-9. 
# One-hot encoding converts these integer labels into binary vectors, where each vector has a length equal to the number of classes (10 in this case) 
# and contains a 1 in the position corresponding to the class label and 0s in all other positions.
#  This representation is useful for training neural networks, as it allows the model to output probabilities for each class.



labels_train=keras.utils.to_categorical(labels_train,10)
labels_test=keras.utils.to_categorical(labels_test,10)

#define the model
model=Sequential()


# Add the first convolutional layer
model.add(Conv2D(32, kernel_size=(3, 3), activation='relu', input_shape=input_shape))
#relu is the activation function that will be used in this layer. It stands for Rectified Linear Unit and is a popular choice for activation functions in deep learning models. It helps introduce non-linearity to the model, allowing it to learn more complex patterns in the data.
# Add a max pooling layer to reduce the spatial dimensions of the output from the convolutional layer

model.add(MaxPooling2D(pool_size=(2, 2)))
# Add a dropout layer to prevent overfitting 
#regularization is a technique used to prevent overfitting in machine learning models. Overfitting occurs when a model learns the training data too well, including its noise and outliers, which can lead to poor performance on new, unseen data. Regularization techniques help to reduce the complexity of the model and improve its generalization ability.
#its a regularization technique that randomly sets a fraction of the input units to 0 at each update during training time, which helps prevent overfitting. In this case, 25% of the input units will be dropped out.
model.add(Conv2D(64, kernel_size=(3, 3), activation='relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))
model.add(Dropout(0.25))

# convert the 2D output from the convolutional layers to one-dimensional output for the fully connected layers
#this layer flattens the output from the previous layers into a one-dimensional vector, which can then be fed into the fully connected layers of the model.
#  This is necessary because the fully connected layers expect a one-dimensional input, while the convolutional and pooling layers produce multi-dimensional outputs.
model.add(Flatten())

# Add a fully connected layer with 128 neurons and ReLU activation
#this layer is a dense layer with 128 neurons and uses the ReLU activation function. The ReLU activation function introduces non-linearity to the model, allowing it to learn more complex patterns in the data. 
# The fully connected layer takes the flattened output from the previous layers and learns to map it to the desired output classes.
model.add(Dense(128, activation='relu'))

#softmax activation function is used in the output layer of a neural network for multi-class classification problems. 
# It converts the raw output scores (logits) from the previous layer into probabilities that sum to 1, allowing the model to make predictions about which class the input belongs to.
# In this case, the output layer has 10 neurons, corresponding to the 10 possible classes (digits 0-9) in the MNIST dataset.

model.add(Dense(10,activation='softmax'))

model.compile(loss=keras.losses.categorical_crossentropy,
              optimizer=keras.optimizers.Adadelta(),
              metrics=['accuracy'])
#now that the model is defined and compiled, we can train it using the training data.
#  The fit() method is used to train the model for a specified number of epochs, with a given batch size, and optionally with validation data to monitor the model's performance on unseen data during training.
model.fit(features_train, labels_train,
          batch_size=batch_size,
          epochs=epochs,
          verbose=1,
          validation_data=(features_test, labels_test))

#so after training the model, we can evaluate its performance on the test data using the evaluate() method. 
# This method computes the loss and accuracy of the model on the test data, which can be used to assess how well the model generalizes to new, unseen data.
score=model.evaluate(features_test,labels_test,verbose=0)
model.save("C:\\Users\\HP\\Downloads\\my_model.h5")


import coremltools
coreml_model = coremltools.converters.convert(model,source='tensorflow')
coreml_model.author = 'Ramaal'
coreml_model.license = 'MIT'
coreml_model.description = 'This model is trained to recognize handwritten digits from the MNIST dataset.'
coreml_model.save('C:\\Users\\HP\\Downloads\\my_model.mlmodel')