# Support Ticket Classifier

A tool that reads a customer message to a bank and says what it is about,
for example "card not arrived" or "extra charge on statement".

## Why I built it
Companies get thousands of support messages every day. Sorting them by
topic automatically saves time.

## The data
Banking77: about 13,000 customer messages to a bank, labeled with
77 topics. 10,003 messages are used for training and 3,080 for testing.

My first attempt used a different dataset (Bitext) that scored 99.8%,
but it is made from templates. When I typed my own messages, like "I have
been charged twice for my order", it gave the wrong topic. So I switched
to Banking77, which is written by real people.

## How it works
1. Turn each message into numbers (TF-IDF)
2. Train a Logistic Regression model on the training messages
3. Test it on messages it has never seen

## Results
- Accuracy on the test set: 87.7%
- Example: "why is there an extra fee on my statement" gave extra_charge_on_statement

## Where it makes mistakes
The topics it mixes up most are ones that mean almost the same thing:

- why_verify_identity vs verify_my_identity (9 messages)
- virtual_card_not_working vs get_disposable_virtual_card (8 messages)
- card_acceptance vs card_not_working (6 messages)
- top_up_reverted vs top_up_failed (6 messages)

The wording of these topics is so similar that even a person could mix
them up. Most of the errors come from near-duplicate topics.

## Finding groups without labels
I also used KMeans to group the messages into 8 clusters, without using
the topic labels, to see what groups the computer finds on its own.
I named each cluster after reading example messages from it.

![Clusters](images/clusters.png)

One cluster is much bigger than the rest and is partly a mix of general
questions, because short, vague messages are hard to group by topic.
This is one reason the labeled model works better.

## Demo
![App](images/app.png)

Live demo: https://akshay-007-bit-support-ticket-classifier.streamlit.app/

## What I learned
- A very high score on easy data can still fail on real messages
- Testing on messages the model has never seen is important
- Reading the mistakes teaches more than the accuracy number
- Clustering finds useful groups, but it needs a human to name them

## Run it yourself
```
pip install -r requirements.txt
python train.py
streamlit run app.py
```

## Tools used
Python, pandas, scikit-learn, matplotlib, Streamlit

## References

1. PolyAI. Banking77 dataset (CC BY 4.0).
   https://github.com/PolyAI-LDN/task-specific-datasets