import joblib

model = joblib.load("model.pkl")

while True:
    message = input("Type a customer message (or quit): ")
    if message == "quit":
        break
    print("Topic:", model.predict([message])[0])