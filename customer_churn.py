#!/usr/bin/env python
# coding: utf-8

# In[1]:


#importing libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, classification_report
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
%matplotlib inline
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import Lasso
from sklearn import metrics
from sklearn.metrics import confusion_matrix

# In[2]:


#importing dataset
data_filename = 'Churn_Modelling.csv'

# In[3]:


df = pd.read_csv(data_filename)

# In[4]:


df

# In[5]:


# Data Preprocessng and cleaning
df.columns

# In[6]:


df.info()

# In[7]:


df.shape

# In[8]:


df.isnull

# In[9]:


missing_percentages = df.isna().sum().sort_values(ascending=False) / len(df)
missing_percentages


# In[10]:


duplicate = df.duplicated().any()
duplicate

# In[11]:


# Data Visualisation
plt.figure(figsize=(30,15))
sns.barplot(x='Age' , y='Exited',data = df[:100],width=0.5)

# In[12]:


plt.figure(figsize=(30,15))
sns.barplot(x='Gender' , y='Exited',data = df[:100],width=0.1)

# In[13]:


plt.figure(figsize=(30,15))
sns.barplot(x='Geography' , y='Exited',data = df[:100],width=0.1)

# In[14]:


plt.figure(figsize=(30,15))
sns.barplot(x='Tenure' , y='Exited',data = df[:100],width=0.2)

# In[15]:


sns.set(style='darkgrid')
sns.pairplot(df[0:500], x_vars=['CreditScore'], y_vars=['Balance'],height=8, aspect=1, kind='scatter')

# In[16]:


df['Exited'].value_counts()

# In[17]:


plt.pie(df['Exited'].value_counts(),labels=['Exited','Not Exited'], autopct = "%0.2f")

# In[18]:


df 

# In[19]:


from sklearn.preprocessing import LabelEncoder
encoder = LabelEncoder()


# In[20]:


df['Gender'] = encoder.fit_transform(df['Gender'])

# In[21]:


columns_to_drop = ['Surname','Geography']

# In[24]:


df =df.drop(columns_to_drop,axis=1)

# In[25]:


df

# In[26]:


#Training the data

# In[27]:


x=df.drop(['Exited'],axis=1)

# In[28]:


y= df['Exited']

# In[29]:


x.drop(columns=['RowNumber','CustomerId',], inplace=True)


# In[30]:


x

# In[31]:


x.info()

# In[32]:


from sklearn.model_selection import train_test_split
x_train , x_test , y_train , y_test = train_test_split(x,y,test_size =0.2,random_state=1)

# In[33]:


from sklearn.ensemble import RandomForestClassifier
rf = RandomForestClassifier(n_estimators=100,random_state=42)

# In[34]:


rf.fit(x_train,y_train)

# In[35]:


scaler = StandardScaler()
x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.fit_transform(x_test)


# In[36]:


y_pred = rf.predict(x_test)

# In[37]:


#Evaluation of model

# In[38]:


accuracy = accuracy_score(y_test, y_pred)
print('Accuracy score:', accuracy*100)

# In[39]:


rf.predict([[850,	0,	43,2	,125510.82	,1,	1	,1	,79084.10]])

# In[40]:


matrix = confusion_matrix(y_test, y_pred)

# In[41]:


from sklearn.metrics import ConfusionMatrixDisplay
disp = ConfusionMatrixDisplay(confusion_matrix = matrix)
disp.plot()

# In[43]:


### Create a Pickle file using serialization 
import joblib
joblib_out = open("classifier.joblib","wb")
joblib.dump(rf, joblib_out)
joblib_out.close()

# In[ ]:



