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

# Model didn't perform well (due to noise probably), we will use polynomial regression

from sklearn.preprocessing import PolynomialFeatures  

x_train, x_test, y_train, y_test = train_test_split(x_data,y_data,test_size=0.45,random_state=0)

#Perform degree 5 polynomial transfromation on the feature horsepower

pf = PolynomialFeatures(degree=5) # Polynomial feature matrix
x_train_poly = pf.fit_transform(x_train[['horsepower']])
x_test_poly = pf.fit_transform(x_test[['horsepower']])

# Create a Linear Regression object
lr_poly = LinearRegression()

# Fit the model to the training data
lr_poly.fit(x_train_poly,y_train)

# Predict using the test data
y_hat_poly = lr_poly.predict(x_test_poly)

# Calculate the first 5 predictions
#print("First 5 predictions using polynomial regression:", y_hat_poly[:5])

# Compare the predicted values with the actual values

#print("First 5 actual values:", y_test[:5].values)

# Display the training and test data along with the predicted values
#PollyPlot(x_train[['horsepower']],x_test[['horsepower']], y_train, y_test, lr_poly, pf)
#plt.show()

# Calculate the R^2 score for the polynomial regression model
r2_score_train = lr_poly.score(x_train_poly, y_train)
#print("R^2 score for training data polynomial regression model:",r2_score_train)

r2_score_test = lr_poly.score(x_test_poly, y_test)
#print("R^2 score for test data polynomial regression model:",r2_score_test)  #Negative R^2 score indicates a poor fit (overfitting)


#Lets see how the R^2 score changes with the degree of the polynomial

Rsqr_test = []

order = [1,2,3,4,5,6,7,8]
for i in order:
    pf = PolynomialFeatures(degree=i)

    x_train_poly = pf.fit_transform(x_train[['horsepower']])

    x_test_poly = pf.fit_transform(x_test[['horsepower']])

    lr_poly.fit(x_train_poly, y_train)
    Rsqr_test.append(lr_poly.score(x_test_poly, y_test))

    max_r2 = max(Rsqr_test)

for i in order:
    if Rsqr_test[i-1] == max_r2:
        print(f"Biggest R^2 score value is {max_r2} for degree {i} polynomial regression model.")

# plt.plot(order, Rsqr_test)
# plt.xlabel('Order of the Polynomial')
# plt.ylabel('R^2 Score')
# plt.title('R^2 Using Test Data')
# plt.show()

#Lets perform a degree 2 polynomial transformation on multiple features

pf = PolynomialFeatures(degree=2)
x_train_poly = pf.fit_transform(x_train[['horsepower', 'curb-weight', 'engine-size', 'highway-mpg','normalized-losses','symboling']])
x_test_poly = pf.fit_transform(x_test[['horsepower', 'curb-weight', 'engine-size', 'highway-mpg','normalized-losses','symboling']])

# Lets import ridge from linear_model module

from sklearn.linear_model import Ridge

# Create a Ridge regression object , setting the alpha parameter to 0.1
RidgeModel = Ridge(alpha=0.1)

# Fit the model to the training data
RidgeModel.fit(x_train_poly, y_train)

# Similar to the other models, we can obtain a prediction with predict
yhat_ridge = RidgeModel.predict(x_test_poly)

#Lets compare the predicted values with the actual values
#print("First 5 predicted values using Ridge regression:", yhat_ridge[:5])
#print("First 5 actual values:", y_test[:5].values)

# Select the alpha parameter so that minimize the error

# Creata a loop to find the best alpha value for Ridge regression
from tqdm import tqdm

Rsqu_test = []
Rsqu_train = []
dummy1 = []
Alpha = 10 * np.array(range(0,1000))
pbar = tqdm(Alpha)

for alpha in pbar:
    RigeModel = Ridge(alpha=alpha) 
    RigeModel.fit(x_train_poly, y_train)
    test_score, train_score = RigeModel.score(x_test_poly, y_test), RigeModel.score(x_train_poly, y_train)
    
    pbar.set_postfix({"Test Score": test_score, "Train Score": train_score})

    Rsqu_test.append(test_score)
    Rsqu_train.append(train_score)

# Plot the R^2 scores for different alpha values
# width = 12
# height = 10
# plt.figure(figsize=(width, height))

# plt.plot(Alpha,Rsqu_test, label='validation data  ')
# plt.plot(Alpha,Rsqu_train, 'r', label='training Data ')
# plt.xlabel('alpha')
# plt.ylabel('R^2')
# plt.legend()
# plt.show()

RigeModel = Ridge(alpha=10) 
RigeModel.fit(x_train_poly, y_train)
print(RigeModel.score(x_test_poly, y_test))


# Grid search for the best alpha value
from sklearn.model_selection import GridSearchCV

# Create a dictionary of the hyperparameters to search 
parameters1 = [{'alpha': [0.001,0.1,1, 10, 100, 1000, 10000, 100000, 100000]}]
print(parameters1)

# Create a Ridge regression object
RR = Ridge()

# Create a ridged grid search object
Grid1 = GridSearchCV(RR, parameters1, cv=4)

# Fit the grid search object to the training data
Grid1.fit(x_data[['horsepower', 'curb-weight', 'engine-size', 'highway-mpg']], y_data) #This object will find the best alpha value for the Ridge regression model

BestRR = Grid1.best_estimator_ #We can assign the best estimator to variable BestRR

# Test model on the test data
print(BestRR.score(x_test[['horsepower', 'curb-weight', 'engine-size', 'highway-mpg']], y_test))