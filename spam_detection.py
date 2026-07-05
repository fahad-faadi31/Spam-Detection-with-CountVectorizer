import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
import string
from sklearn.metrics import(accuracy_score,precision_score,recall_score,f1_score,confusion_matrix)

df=pd.read_csv("spam.csv",encoding="latin-1")

df=df.drop(columns=['Unnamed: 2','Unnamed: 3','Unnamed: 4'])
df = df.rename(columns={'v1':'label','v2':'message'})

# Showing the Ham vs Spam bar graph
df['label'].value_counts().plot(kind='bar')
plt.title("Spam vs Ham Messages")
plt.xlabel("Message Type")
plt.ylabel("Count")
plt.show()

df['noOfCharacters']=df['message'].apply(len)
df['noOfWords']=df['message'].apply(lambda x: len(x.split()))
df['noOfSentences']=df['message'].apply(lambda x:x.count('.')+x.count('!')+x.count('?'))
# Box Plot
plt.figure(figsize=(6,5))
df.boxplot(column='noOfCharacters',by='label')
plt.title("Characters in Ham vs Spam")
plt.suptitle("")
plt.xlabel("Label")
plt.ylabel("Number of Characters")
plt.show()

df['message']=df['message'].str.lower()
df['message']=df['message'].apply(lambda x:''.join(char for char in x if char not in string.punctuation))
df = df.drop_duplicates()

le=LabelEncoder()
df['label']=le.fit_transform(df['label'])

cv=CountVectorizer()
X=cv.fit_transform(df['message'])
y=df['label']

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

#############     Multinomial Naive Bayes

print("**Multinomial Naive Bayes")

model=MultinomialNB()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

print("Accuracy:",accuracy_score(y_test,y_pred))
print("Precision:",precision_score(y_test,y_pred))
print("Recall:",recall_score(y_test,y_pred))
print("F1 Score:",f1_score(y_test,y_pred))

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6,5))
sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',xticklabels=['Ham', 'Spam'],yticklabels=['Ham', 'Spam'])
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Confusion Matrix - Multinomial Naive Bayes")
plt.show()

#############     Logistic Regression

print("**Logistic Regression")

model=LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

y_pred=model.predict(X_test)

print("Accuracy:",accuracy_score(y_test,y_pred))
print("Precision:",precision_score(y_test,y_pred))
print("Recall:",recall_score(y_test,y_pred))
print("F1 Score:",f1_score(y_test,y_pred))

cm=confusion_matrix(y_test,y_pred)

plt.figure(figsize=(6,5))
sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',xticklabels=['Ham', 'Spam'],yticklabels=['Ham', 'Spam'])
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Confusion Matrix - Logistic Regression")
plt.show()

#############     Support Vector Machine

print("**Support Vector Machine")

model=SVC()
model.fit(X_train,y_train)

y_pred=model.predict(X_test)

print("Accuracy:",accuracy_score(y_test,y_pred))
print("Precision:",precision_score(y_test,y_pred))
print("Recall:",recall_score(y_test,y_pred))
print("F1 Score:",f1_score(y_test,y_pred))

cm=confusion_matrix(y_test,y_pred)
plt.figure(figsize=(6,5))
sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',xticklabels=['Ham', 'Spam'],yticklabels=['Ham', 'Spam'])
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Confusion Matrix - Support Vector Machine")
plt.show() 


#############     Predict New Message

nb_model=MultinomialNB()
nb_model.fit(X_train,y_train)

lr_model=LogisticRegression(max_iter=1000)
lr_model.fit(X_train,y_train)

svm_model=SVC()
svm_model.fit(X_train,y_train)

print("\nChoose Algorithm")
print("1. Multinomial Naive Bayes")
print("2. Logistic Regression")
print("3. Support Vector Machine")
choice=int(input("Enter your choice: "))
new_message=input("Enter your message: ")
new_message=new_message.lower()
new_message=''.join(char for char in new_message if char not in string.punctuation)
new_message=cv.transform([new_message])
if choice==1:
    prediction=nb_model.predict(new_message)
elif choice==2:
    prediction=lr_model.predict(new_message)
elif choice==3:
    prediction=svm_model.predict(new_message)
else:
    print("Invalid Choice")
    exit()
if prediction[0]==0:
    print("\nPrediction: Ham Message")
else:
    print("\nPrediction: Spam Message")