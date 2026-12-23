# Consumer Complaint NLP Pipeline

## Run locally (Python 3.11 or newer)
    pip install -r requirements.txt
    streamlit run app.py

The trained model (model.joblib) is included. To retrain, copy consumer_complaints.csv
into this folder and run `python train.py` (about 1 to 3 minutes).

## Deploy on Streamlit Community Cloud
1. Upload these files to a GitHub repository (do NOT upload the CSV; it is too large).
2. On share.streamlit.io create an app from the repository, main file `app.py`.
3. In Advanced settings choose Python 3.12.

## Where each task is
| Task | Code | App tab |
|---|---|---|
| 1 Preprocessing | nlp_utils.py | 1 |
| 2 BoW and TF-IDF | app.py (TF-IDF also in train.py) | 2 |
| 3 POS and NER | app.py | 3 |
| 4 Classification | train.py | 4 & 6 |
| 5 Evaluation | train.py | 5 |
| 6 Deployment | app.py | 4 & 6 |

## Method
Only complaints with a written narrative are used (65,646 after removing duplicates).
Split: 70% train, 15% validation, 15% test, stratified by product.
Naive Bayes, Logistic Regression and Linear SVM are compared on validation macro F1.
Linear SVM was chosen: test accuracy 86%, macro F1 74%.
https://complaint-nlp-project-lp57cnauxpowvkuiy8lzaz.streamlit.app/
