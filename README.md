# 📱 Second-Hand Mobile Phone Price Predictor

A Machine Learning-based web application that predicts the resale price of second-hand mobile phones based on their specifications, age, and condition.

## 🚀 Project Overview

This project uses **Linear Regression**, a supervised Machine Learning algorithm, to estimate the resale value of used smartphones.

Users can enter mobile phone details through a web interface and get an estimated selling price.

## ✨ Features

- Predicts second-hand mobile phone prices.
- Takes mobile specifications as input.
- Uses a trained Machine Learning model.
- Interactive web interface using Flask.
- Displays predicted price in INR (₹).

## 🛠️ Technologies Used

- Python
- Pandas
- Scikit-learn
- Flask
- HTML
- CSS
- Linear Regression

## 📊 Dataset Information

The dataset contains 50 second-hand mobile phone records with the following features:

| Feature | Description |
|---|---|
| Brand | Mobile phone brand |
| Age (Months) | Phone age |
| RAM (GB) | RAM capacity |
| Storage (GB) | Storage capacity |
| Condition | Phone condition |
| Has Box | Box availability |
| Has Bill | Bill availability |
| Price (INR) | Mobile resale price |

## 📂 Project Structure

```text
Second_Hand_Mobile_Price_Predictor/
│
├── app.py
├── second_hand_phone_price.py
├── phones.csv
├── model_bundle.pkl
├── static/
│   └── style.css
├── templates/
│   └── index.html
├── .gitignore
└── README.md
```

## ⚙️ How to Run

**1. Clone the repository**

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

**2. Install dependencies**

```bash
pip install pandas scikit-learn flask
```

**3. Run the application**

```bash
python app.py
```

**4. Open the local URL shown in your terminal.**

## 🎯 Project Objective

To apply Machine Learning concepts to a real-world problem and estimate the resale value of used smartphones.

## 👨‍💻 Author

**Gaurav Chaturvedi**

- GitHub: [GauravChaturvedi2504](https://github.com/Gauravchaturvedi2504)

---

*Developed as a Machine Learning learning project.*
