# Detecting-Fake-News
Building a classical machine learning model that can determine whether a news item is REAL or fake with over 90% accuracy
#Импортируем необходимые библиотеки
import numpy as np
import pandas as pd
import itertools
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import classification_report
from sklearn.metrics import accuracy_score, confusion_matrix

from google.colab import drive #Загружаем Dataset в Google Drive
drive.mount('/content/drive')
drive_file_path = "/content/drive/MyDrive/fake_news.csv"
df = pd.read_csv("/content/drive/MyDrive/fake_news.csv")
print(df.head())
df.shape #Проверяем размерность датасета
df.head() #Смотрим первые пять строк датасета
df.tail() #Смотрим последние пять строк датасета
df.isnull() #Проверяем наличие пропусков в датасете
df.isnull().sum() #Считаем количество пропусков в датасете
df.label
df.label.value_counts() #Смотрим количество поддельных и реальных данных
#Cтроим столбчатую диаграмму количества поддельных и реальных данных.
i = df.label.value_counts()
fig = go.Figure(data=[go.Bar(
    x=['Real', 'Fake'], y=i,
    text = i,
    textposition='auto',
)])
fig.show()
#Разделение данных на тренировочные и тестовые
X_train,X_test,y_train,y_test=train_test_split(df['text'], df.label, test_size=0.2, random_state=7)
X_train
y_train
y_train.shape
X_test.shape
y_test.shape
#Инициализация TfidfVectorizer
tfidf_vectorizer=TfidfVectorizer(stop_words='english', max_df=0.7)
#Данные обучения и тестирования Fit and Transform
tfidf_train=tfidf_vectorizer.fit_transform(X_train) 
tfidf_test=tfidf_vectorizer.transform(X_test)
#Инициализируем PassiveAggressiveClassifier
pac=PassiveAggressiveClassifier(max_iter=50)
pac.fit(tfidf_train,y_train)
y_pred=pac.predict(tfidf_test)
# Находим точность
score=accuracy_score(y_test,y_pred)
print(f'Accuracy: {round(score*100,2)}%')
#Создадим матрицу ошибок
confusion_mat = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(confusion_mat, annot=True, fmt='d', cmap='Blues', xticklabels=['FAKE', 'REAL'], yticklabels=['FAKE', 'REAL'])
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.title('Confusion Matrix')
plt.show()
# Создаем отчет
print('\n clasification report:\n',classification_report(y_test,y_pred))
# Прогнозирование с использованием новых данных (не из набора данных)
ii=['This is a really important question, Lambert says. “I don’t want to be passed along to two or three people,” she says. “I want one person to contact.” There may be specific contact points for different areas, she adds, such as the director of nursing for related questions. However, “I want to know that I can pop into the executive director’s office anytime, ask any question and make any kind of complaint,” she emphasizes. “I want to know that person is available. Because sometimes, you have to go up to that level.""']
ii=tfidf_vectorizer.transform(ii)
y_pred=pac.predict(ii)
y_pred
