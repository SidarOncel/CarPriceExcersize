import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
import requests
import micropip
import ipywidgets
from ipywidgets import interact, interactive, fixed, interact_manual

warnings.filterwarnings("ignore")

#Download the dataset
url = 'https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/IBMDeveloperSkillsNetwork-DA0101EN-SkillsNetwork/labs/Data%20files/module_5_auto.csv'
file_name = 'module_5_auto.csv'

response = requests.get(url)
with open(file_name, 'wb') as file:
    file.write(response.content)

# Load the dataset
df = pd.read_csv(file_name)

# Display the first few rows of the dataset
df = df.select_dtypes(include=[np.number])  # Select only numeric columns

# Remove columns that do not provide useful information
df.drop(['Unnamed: 0.1', 'Unnamed: 0'], axis=1, inplace=True)

#print(df.head())

# Function for plotting
def DistributionPlot(RedFunction, BlueFunction, RedName, BlueName, Title):
    width = 12
    height = 10
    plt.figure(figsize=(width, height))
    
    ax1 = sns.kdeplot(RedFunction, color="r", label=RedName)
    ax2 = sns.kdeplot(BlueFunction, color="b", label=BlueName, ax=ax1)

    plt.title(Title)
    plt.xlabel('Price (in dollars)')
    plt.ylabel('Proportion of Cars')
    plt.show()
    plt.close()

def PollyPlot(xtrain, xtest, y_train, y_test, lr,poly_transform):
    width = 12
    height = 10
    plt.figure(figsize=(width, height))
    
    
    #training data 
    #testing data 
    # lr:  linear regression object 
    #poly_transform:  polynomial transformation object 

    xmax=max([xtrain.values.max(), xtest.values.max()])

    xmin=min([xtrain.values.min(), xtest.values.min()])

    x=np.arange(xmin, xmax, 0.1)


    plt.plot(xtrain, y_train, 'ro', label='Training Data')
    plt.plot(xtest, y_test, 'go', label='Test Data')
    plt.plot(x, lr.predict(poly_transform.fit_transform(x.reshape(-1, 1))), label='Predicted Function')
    plt.ylim([-10000, 60000])
    plt.ylabel('Price')
    plt.legend()


#Spit the data into test and training sets
y_data = df['price']

# Drop the price data from the dataset to create feature set
x_data = df.drop(['price'],axis=1)

# Split the data into training and testing sets
from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x_data, y_data, test_size=0.2, random_state=1 )

#print("Training set size:", x_train.shape[0])
#print("Testing set size:", x_test.shape[0])

# Import linear regression fromm linear_model module
from sklearn.linear_model import LinearRegression

# Create a linear regression object
lr = LinearRegression()

#Fit the data to the model 
lr.fit(x_train[['horsepower']], y_train)

# Calculate the R^2 score
#print("R^2 score for horsepower:", lr.score(x_train[['horsepower']], y_train))


# Calculate the R^2 score for the test set
#print("R^2 score for horsepower test set:", lr.score(x_test[['horsepower']], y_test))

# Import the cross validation module
from sklearn.model_selection import cross_val_score

# Perform cross-validation
Rcross = cross_val_score(lr, x_data[['horsepower']], y_data, cv = 4)


#print("Cross-validation scores for horsepower:", Rcross)

# Calculate the mean and standard deviation of the cross-validation scores
#print("Mean of cross-validation scores for horsepower:", Rcross.mean())
#print("Standard deviation of cross-validation scores for horsepower:", Rcross.std())

# Negative R^2 score

Rcross_neg = cross_val_score(lr, x_data[['horsepower']], y_data, cv = 4, scoring='neg_mean_squared_error')
#print("Negative cross-validation scores for horsepower:", Rcross_neg)

# Predict the price using cross prediction

from sklearn.model_selection import cross_val_predict


y_hat = cross_val_predict(lr, x_data[['horsepower']], y_data, cv=4)

#print(y_hat[:5]) # Display the first 5 predictions

#Create a multiple linear regression model

lr_mltp = LinearRegression()

# Fit the model to the training data
lr_mltp.fit(x_train[['horsepower', 'curb-weight', 'engine-size', 'highway-mpg']], y_train)

# Predict using the training data 
y_hat_train = lr_mltp.predict(x_train[['horsepower', 'curb-weight', 'engine-size', 'highway-mpg']])
#print("First 5 predictions using multiple linear regression:", y_hat_train[:5])

# Predict using the test data
y_hat_test = lr_mltp.predict(x_test[['horsepower', 'curb-weight', 'engine-size', 'highway-mpg']])
#print("First 5 predictions using multiple linear regression on test data:", y_hat_test[:5])

# Perform model evaluation visualization

import matplotlib.pyplot as plt
import seaborn as sns 

# Plot the distribution of predicted values using training data vs. training data distribution

#Title = "Distribution Plot of Predicted Values using Training Data vs. Training Data Distribution"
#DistributionPlot(y_train, y_hat_train, "Actual Values (Train)", "Predicted Values (Train)", Title)

# Plot the distribution of predicted values using test data vs. test data distribution
#Title = "Distribution Plot of Predicted Values using Test Data vs. Test Data Distribution"
#DistributionPlot(y_test, y_hat_test, "Actual Values (Test)", "Predicted Values (Test)", Title)
