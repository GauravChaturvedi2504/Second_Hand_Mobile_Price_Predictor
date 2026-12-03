import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder , StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error , r2_score 
import joblib 

df = pd.read_csv("phones.csv")


print(df.head())
print(df.shape)
print(df.info())
print(df.isnull().sum())
print(df.duplicated().sum())
print(df.describe())
print(df.describe(include="str"))
print(df.columns)
print(df["brand"].value_counts())
print(df["condition"].value_counts())
print(df["has_box"].value_counts())
print(df["has_bill"].value_counts())
print(df["price_rs"].mean())
print(df["price_rs"].min(), df["price_rs"].max())

X = df.drop("price_rs", axis=1)
y = df["price_rs"]
X.shape, y.shape

num = ["age_months", "ram_gb", "storage_gb"]
cat = ["brand", "condition"]
binary = ["has_box", "has_bill"]
X["has_box"] = X["has_box"].map({"yes": 1, "no": 0})
X["has_bill"] = X["has_bill"].map({"yes": 1, "no": 0})
X_train, X_test, y_train, y_test = train_test_split(
    X,y, test_size=0.2, random_state=42)

print(X_train.shape, X_test.shape)
print(y_train.shape, y_test.shape)

enc = OneHotEncoder(drop="first",sparse_output=False, handle_unknown="ignore")

X_train_cat = enc.fit_transform(X_train[cat])
X_test_cat = enc.transform(X_test[cat])

scaler = StandardScaler()
X_train_num = scaler.fit_transform(X_train[num])
X_test_num = scaler.transform(X_test[num])

def glue(num_data, cat_data, binary_data):
    num_df = pd.DataFrame(num_data, columns=num)
    cat_df = pd.DataFrame(cat_data, columns=enc.get_feature_names_out(cat))
    binary_df = binary_data.reset_index(drop=True)
    return pd.concat([num_df, cat_df, binary_df], axis=1)

X_train_processed = glue(X_train_num, X_train_cat, X_train[binary])
X_test_processed = glue(X_test_num, X_test_cat, X_test[binary])
print(X_train_processed.shape)
print(X_test_processed.shape)

model = LinearRegression()

model.fit(X_train_processed, y_train)

model_data = {"model":model, "encoder":enc, "scaler":scaler, "num":num, "cat":cat, "binary":binary}
joblib.dump(model_data, "model_bundle.pkl")

print("Model saved successfully")

train_pred = model.predict(X_train_processed)
y_pred = model.predict(X_test_processed)

comparison = pd.DataFrame({"Actual Price": y_test.values , "Predicted Price": y_pred})
print(comparison)

train_r2 = r2_score(y_train, train_pred)
test_r2 = r2_score(y_test, y_pred)
print("Training R2:", train_r2)
print("Testing R2:", test_r2)



mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Mean Absolute Error:", mae)
print("R2 Score:", r2)
print("Model Intercept:", model.intercept_)

for name, coef in zip(
    X_train_processed.columns, model.coef_
):
    print(f"{name:22s} {coef:8.2f}")

# New Mobile Prediction

new_mobile = pd.DataFrame({
    "brand":["Samsung"],
    "age_months":[12],
    "ram_gb":[8],
    "storage_gb":[128],
    "condition":["good"],
    "has_box":[1],
    "has_bill":[1]
})    

new_mobile_cat = enc.transform(new_mobile[cat])
new_mobile_num = scaler.transform(new_mobile[num])

new_mobile_processed = glue(
    new_mobile_num ,
    new_mobile_cat ,
    new_mobile[binary]
)

predicted_price = model.predict(new_mobile_processed)

print("Estimated Mobile Price: ", round(predicted_price[0], 2))

print(df["brand"].unique())
print(df["condition"].unique())