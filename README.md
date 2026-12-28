# House Price Prediction

A web app that estimates house prices

## Problem
Predicting House prices (in Indian cities) by considering few key features which will be helpful
to get ideas about house price variation around India.

## Dataset
- Source: [House Price dataset on kaggle](https://www.kaggle.com/datasets/juhibhojani/house-price)
- Dataset size: 187531 rows and 21 columns
- Columns:Index, Title, Description, Amount(in rupees),Price (in rupees), location, Carpet Area, Status, Floor, Transaction, Furnishing, facing,overlooking, Society,Bathroom, Balcony, Car Parking, Ownership, Super Area,Dimensions,Plot Area
- Target column: Amount(in rupees)

## Cleaning
- Dropped duplicates
- Dropped columns with 50% or more missing values(Society,Car Parking,Super Area,Dimensions,Plot Area)
- Dropped unnecesary columns (Index ~ meaningless , Price (in rupees) ~ would cause data leakage)
- Removed 'Call for Price' rows
- Replaced null values of categorical featrues with "unknown" (Transaction,location,description,facing,overlooking and ownership)
- Converted necessary columns to numerical (Balcony,Bathroom)
- Cleaned target column and converted to rupees
- Unit conversion in other columns (Carpet Area)
- Feature engineering (bhk,has_pool,has_park,Main_road,floor_no,floor_total,floor_ratio,Log_amount)
- Outlier limits (Carpet Area, Transaction, Amount( in rupees))
- Added area_missing column to flag unknown carpet area
- Removed duplicates again after cleaning (final data:63,341 rows)


## Key findings

**Target**: Amount(Price) was strongly right skewed(12.227).After a log transformation the skew was0.626, so Log_amount is the target column.

**Numeric columns**: Carpet area,Balcony, Bathroom, BHK are all right skewed, with most flats small and only few very large. Tree models don't need a transform. When a linear model is used, trying a log on carpet area is better.

**Categorical columns**: In Transaction 'other' and 'unknown' make up 0.18% of rows, so they're too few to learn from.They could be grouped or dropped.

**Bedrooms, Bathrooms, Balconies**: The median price rises steadily as BHK,Bathroom, Balcony increase, so these are useful predictors. The pattern flattens at high values, where there are few rows.

**Yes/No flags**: has_park, has_pool ,Main_road have almost the same median price in both groups, so they're weak features on their own.

**Correlations with price**: Bathroom(0.70), BHK(0.66), Carpet Area(0.68) are the strongest links to Log_amount.

**Correlation between features**: Carpet Area, Bathroom, and BHK correlate with each other(Carpet Area -Bathroom :0.72, Carpet Area -BHK :0.71, Bathroom -BHK :0.80). They carry overlapping information, which matters mainly for linear models.


## Model Comparisons
|Model|MAE(log)|RMSE(log)|R2|
|---|---|---|---|
|Random Forest|0.266|0.367|0.788
|Ridge Regression|0.303|0.407|0.739
|Linear Regression|0.303|0.407|0.739
|Lasso Regression|0.310|0.414|0.730
|Decision Tree|0.349|0.486|0.627

- 5-fold cross-validation on training data,before tuning.Lower RMSE and higher R2 are better.
- After tuning,Random Forest imprved toa an RMSE of 0.360 

## Final results
- Model     : Random Forest (tuned with grid search)
- Test R2   : 0.80
- Typical (median) error : about 20%

## Limitations
- Prices are listing prices, not final sale prices
- Works only for the locations in the dataset
- Typical error is about 20%: half of the test predictions are off by more than about 20%
- Feature importance has not been analysed yet

## How to run
```
pip install -r requirements.txt
streamlit run app.py
```
## Live app
[Try the app](https://housepriceprediction-niroshikaekanayake.streamlit.app)

Note: prices are estimated based on listing data

## API (runs locally)
Built with FasrAPI, with input validation.
```
uvicorn api:app --reload
```

Then open http://127.0.0.1:8000/docs