import matplotlib.pyplot as plt

print('Setting Up')
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

from utilis import *
from sklearn.model_selection import train_test_split

path = 'myData'
data = importDataInfo(path)

#it's a regression problem

data = balanceData(data, display = False)

imagesPath, steerings = loadData(path, data)
# print(imagesPath[0], steering[0])

xTrain, xVal, yTrain, yVal = train_test_split(imagesPath, steerings, test_size = 0.2, random_state = 5) # 80% - training, 20% - validation
print('Total Traing Images: ', len(xTrain))
print('Total Validation Images: ', len(xVal))

# creating nvidea's model
model = createModel()
model.summary()

#training model
history = model.fit(batchGen(xTrain, yTrain, 100, 1), steps_per_epoch=300, epochs = 10,
          validation_data = batchGen(xVal, yVal, 100, 0), validation_steps = 200)

#saving and plotting model
model.save('model1.h5')
print('MODEL SAVED')

plt.plot(history.history['loss'])
plt.plot(history.history['val_loss'])
plt.legend(['Training', 'Validation'])
plt.ylim([0,1])
plt.title('Loss')
plt.xlabel('Epoch')
plt.show()

