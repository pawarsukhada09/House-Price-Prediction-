import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split as tts
from sklearn.linear_model import LinearRegression
from sklearn.metrics import*
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras import models

st.set_page_config(page_title = "House Price Prediction App",
                  page_icon = '. ..🏠🏠', layout = 'wide')

st.title("🏡 House Price Prediction (ML + ANN)")
st.write("This app predicts house prices based on trained Machine Learning models.")

house_price = pd.read_csv("House Price India.csv")

st.header('Understand Dataset')
st.table(house_price.head())
st.table(house_price.info())

st.header('Statistical Summary')
st.dataframe(house_price.describe())

st.header('Feature and target Variables')
c1,c2 = st.columns(2)
features = house_price[['number of bedrooms','number of bathrooms','Area of the house(excluding basement)',
                        'Area of the basement','Built Year','Postal Code','Renovation Year',
                        'Number of schools nearby','Distance from the airport']]
target = house_price['Price']
c1.table(features.head())
c2.table(target.head())

st.header('Univariant Analysis')
c3,c4,c5,c6,c7,c8,c9,c10,c11,c12 = st.columns(10)

fig1 = plt.figure(figsize=(10,4))
sns.boxplot(y = house_price['number of bedrooms'])
c3.pyplot(fig1)

fig2 = plt.figure(figsize=(10,4))
sns.boxplot(y = house_price['number of bathrooms'])
c4.pyplot(fig2)

fig3 = plt.figure(figsize=(10,4))
sns.boxplot(y = house_price['Area of the basement'])
c5.pyplot(fig3)

fig4 = plt.figure(figsize=(10,4))
sns.boxplot(y = house_price['Built Year'])
c6.pyplot(fig4)

fig5 = plt.figure(figsize=(10,4))
sns.boxplot(y = house_price['Postal Code'])
c7.pyplot(fig5)

fig6 = plt.figure(figsize=(10,4))
sns.boxplot(y = house_price['Area of the house(excluding basement)'])
c8.pyplot(fig6)

fig7 = plt.figure(figsize=(10,4))
sns.boxplot(y = house_price['Renovation Year'])
c9.pyplot(fig7)

fig8 = plt.figure(figsize=(10,4))
sns.boxplot(y = house_price['Number of schools nearby'])
c10.pyplot(fig8)

fig9 = plt.figure(figsize=(10,4))
sns.boxplot(y = house_price['Distance from the airport'])
c11.pyplot(fig9)

st.header('Bivariant Analysis')
fig10 = plt.figure(figsize=(18,25))
for i, feature in enumerate(features, 1):
    plt.subplot(5, 2, i)
    sns.scatterplot(data=df, x=feature, y=target, alpha=0.5)
    plt.title(f"{feature} vs {target}")
    plt.xlabel(feature)
    plt.ylabel("Price")
c12.pyplot(fig10)

st.header("Heat map")
c13,c14,c15,c16 = st.columns(4)
ht_features = ['number of bedrooms','number of bathrooms','Area of the house(excluding basement)',
               'Area of the basement','Built Year','Postal Code','Renovation Year','Number of schools nearby',
               'Distance from the airport','Price']
corr_matrix = house_price[ht_features].corr()
fig11 = plt.figure(figsize=(12, 8))
sns.heatmap(corr_matrix,annot=True,cmap='coolwarm',fmt='.2f',linewidths=0.5)
c13.pyplot(fig11)

fig12 = plt.figure(figsize=(15, 12))

for i, feature in enumerate(features, 1):
    plt.subplot(5, 2, i)
    sns.histplot(df[feature], kde=True, color='blue')
    plt.title(f"Distribution of {feature}")
c14.pyplot(fig12)

st.header("Linear Regression Analysis")
X_train, X_test, y_train, y_test = tts(features, target, test_size=0.2, random_state=42)

lr = LinearRegression()
lr.fit(X_train, y_train)

joblib.dump(lr, "models/linear_regression.pkl")
y_pred_lr = lr.predict(X_test)
mae_lr = mean_absolute_error(y_test,y_pred_lr)
mse_lr = mean_squared_error(y_test,y_pred_lr)
rmse_lr = np.sqrt(mse)
r2_lr = r2_score(y_test,y_pred_lr)
st.header("R Square:")
st.subheader(r2_lr)

st.header("Random Forest Regressor")
X = house_price[features]  
y = house_price['Price']
Xtrain, Xtest, ytrain, ytest = tts(X, y, test_size=0.2, random_state=42)
rf = RandomForestRegressor(random_state=42)
rf.fit(Xtrain, ytrain)
joblib.dump(rf, "models/random_forest.pkl")

importance = pd.DataFrame({'Feature': features,'Importance': 
                           rf.feature_importances_}).sort_values(by='Importance', ascending=False)
fig13 = plt.figure(figsize=(10,6))
sns.barplot(data=importance, x='Importance', y='Feature', palette='viridis')
plt.title("Feature Importance using Random Forest")
c15.pyplot(fig13)
y_pred_rf = rf.predict(Xtest)
mae_rf = mean_absolute_error(ytest, y_pred_rf)
mse_rf = mean_squared_error(ytest, y_pred_rf)
rmse_rf = np.sqrt(mse)
r2_rf = r2_score(ytest, y_pred_rf)
st.header("R Square:")
st.subheader(r2_rf)

st.header("Artifical Neural Network ANN")
X_train1, X_test1, y_train1, y_test1 = tts(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train1 = scaler.fit_transform(X_train1)
X_test1 = scaler.transform(X_test1)
classifier = models.Sequential()
classifier.summary()
model = Sequential()
model.add(Dense(64, activation='relu', input_dim=X_train.shape[1]))
model.add(Dense(32, activation='relu'))
model.add(Dense(1))
joblib.dump(model, "models/ann_model.pkl")

model.compile(optimizer='adam', loss='mean_squared_error')
history = model.fit(X_train1, y_train1,validation_split=0.2,
                    epochs=100,batch_size=32,verbose=1)
fig14 = plt.figure(figsize=(10,6))
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.title("Training vs Validation Loss")
plt.legend()
c16.pyplot(fig14)
results = model.evaluate(X_test1, y_test1)
y_pred_ann = model.predict(X_test1)
mae_ann = mean_absolute_error(y_test1,y_pred_ann)
mse_ann = mean_squared_error(y_test1,y_pred_ann)
rmse_ann = np.sqrt(mse_ann)
r2_ann = r2_score(y_test1,y_pred_ann)
st.header("R Square:")
st.subheader(r2_ann)






