import os
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans

os.makedirs("images", exist_ok=True)

# load the messages
data = pd.read_csv("data/banking_train.csv")
data.columns = ["text", "topic"]

# turn words into numbers
vectorizer = TfidfVectorizer(stop_words="english")
numbers = vectorizer.fit_transform(data["text"])

# group the messages into 8 clusters (the topics are not used)
kmeans = KMeans(n_clusters=8, random_state=42, n_init=10)
data["cluster"] = kmeans.fit_predict(numbers)

# look at 3 messages from each cluster
for i in range(8):
    print("Cluster", i)
    print(data[data["cluster"] == i]["text"].head(3).to_string())
    print()

# names I gave the clusters after reading them
names = ["PIN locked", "Cash withdrawals", "Top-up and transfer fees",
         "Delivery and tracking", "Virtual card order", "Exchange rate",
         "Card not arrived", "Extra charges"]

# draw how many messages are in each cluster
counts = data["cluster"].value_counts().sort_index()
plt.figure(figsize=(9, 5))
plt.barh(names, counts)
plt.title("What customers write about (found without labels)")
plt.xlabel("Number of messages")
plt.tight_layout()
plt.savefig("images/clusters.png", dpi=150)
plt.show()