# Social Network Ads Prediction (Classification)

**Dataset:** Kaggle (place CSV as `data/Social_Network_Ads.csv`)

Predict whether a user purchases a product using:
- Gender mapping (Male=1, Female=0)
- MinMax scaling
- SVM classifier (SVC)

## Run
```bash
pip install -r requirements.txt
python src/main.py --data_path data/Social_Network_Ads.csv
```

## Note about your notebook
Your notebook had `pd.get_dummies(x, ...)` before defining `x`.  
In this script, the line is removed (your mapping is already enough) so it runs cleanly, but the rest is the same logic.
"# social-network-ads-classification" 
