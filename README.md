#  SMS Spam Detection using Machine Learning

A Machine Learning project that classifies SMS messages as **Spam** or **Ham (Not Spam)** using Natural Language Processing (NLP) and multiple machine learning algorithms.

---

##  Project Overview

This project uses Machine Learning techniques to automatically detect whether an SMS message is **Spam** or **Ham**.

The complete workflow includes:

- Data Cleaning
- Exploratory Data Analysis (EDA)
- Text Preprocessing
- Feature Extraction using CountVectorizer
- Model Training
- Model Evaluation
- Predicting New SMS Messages

---

##  Dataset

The project uses the **SMS Spam Collection Dataset**.

### Dataset Information

- Total Messages: **5572**
- Ham Messages: **4825**
- Spam Messages: **747**

The dataset contains two columns:

| Column | Description |
|--------|-------------|
| label | Ham or Spam |
| message | SMS Message |

---

##  Libraries Used

- Pandas
- Matplotlib
- Seaborn
- Scikit-learn

---

##  Exploratory Data Analysis

The following analysis was performed:

- Spam vs Ham Distribution
- Character Count
- Word Count
- Sentence Count
- Character Box Plot
- Confusion Matrix Visualization

---

##  Data Preprocessing

The following preprocessing steps were applied:

- Removed unnecessary columns
- Renamed dataset columns
- Converted text to lowercase
- Removed punctuation
- Encoded labels using LabelEncoder

---

##  Feature Extraction

The project uses **CountVectorizer** to convert SMS messages into numerical vectors that can be processed by machine learning algorithms.

---

##  Machine Learning Models

Three machine learning models were trained and compared:

- Multinomial Naive Bayes
- Logistic Regression
- Support Vector Machine (SVM)

---

##  Model Performance

| Model | Accuracy | Precision | Recall | F1 Score |
|--------|----------|-----------|--------|----------|
| Multinomial Naive Bayes | **97.85%** | **0.92** | **0.92** | **0.92** |
| Logistic Regression | **97.85%** | **0.992** | **0.847** | **0.914** |
| Support Vector Machine | **97.58%** | **1.00** | **0.82** | **0.901** |

---

## Visualizations

### Spam vs Ham Distribution

![Spam vs Ham](images/spam_ham_bar_graph.png)

### Character Distribution

![Character Box Plot](images/character_boxplot.png)

### Confusion Matrix - Multinomial Naive Bayes

![Naive Bayes](images/confusion_matrix_nb.png)

### Confusion Matrix - Logistic Regression

![Logistic Regression](images/confusion_matrix_lr.png)

### Confusion Matrix - Support Vector Machine

![SVM](images/confusion_matrix_svm.png)

---

##  Predict New Messages

Users can:

- Select a machine learning algorithm
- Enter a custom SMS message
- Receive a prediction indicating whether the message is **Spam** or **Ham**

Example:

```
Choose Algorithm

1. Multinomial Naive Bayes
2. Logistic Regression
3. Support Vector Machine

Enter your choice: 1

Enter your message:
Congratulations! You have won a FREE lottery.

Prediction:
Spam Message
```

---

##  Project Structure

```
Spam-Detection/
│
├── dataset/
│   └── spam.csv
│
├── images/
│   ├── spam_ham_bar_graph.png
│   ├── character_boxplot.png
│   ├── confusion_matrix_nb.png
│   ├── confusion_matrix_lr.png
│   └── confusion_matrix_svm.png
│
├── spam_detection.py
└── README.md
```

---

## How to Run

1. Clone this repository.

```
git clone https://github.com/yourusername/Spam-Detection.git
```

2. Open the project folder.

3. Make sure the dataset is inside the **dataset** folder.

4. Install the required Python libraries if needed.

5. Run:

```
python spam_detection.py
```

---

##  Future Improvements

- Implement TF-IDF Vectorizer
- Remove Stop Words
- Apply Stemming and Lemmatization
- Train on larger and more modern spam datasets
- Build a FastAPI backend
- Create a web interface
- Deploy the application online

---

##  Learning Outcomes

Through this project, I learned:

- Data Cleaning
- Exploratory Data Analysis (EDA)
- Text Preprocessing
- CountVectorizer
- Label Encoding
- Train-Test Split
- Multinomial Naive Bayes
- Logistic Regression
- Support Vector Machine
- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix

---

## Author

**Muhammad Fahad**

Software Engineering Student

Interested in:
- Machine Learning
- Artificial Intelligence
- Data Science
- Python Development