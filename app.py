import streamlit as st
import pandas as pd
import numpy as np
import joblib

model=joblib.load('house_price_model.pkl')

# Cat features drodown choices extraction from the model
encoder=model.named_steps['preprocessor'].named_transformers_['cat'].named_steps['encoder']
location,transaction,furnishing,facing,ownerships=encoder.categories_

st.title('House Price Prediction')
st.header('Enter House Details')

# Getting user inputs fr cstegorical vars
location=st.selectbox('Location',location)
transaction=st.selectbox('Transaction',transaction)
furnishing=st.selectbox('Furnishing',furnishing)
facing=st.selectbox('Facing',facing)
ownerships=st.selectbox('Ownership',ownerships)

carpet_area=st.number_input('Carpet area in sqft (0 if unknown)',0,10000,1000)
bhk=st.number_input('BHK',1,10,2)
bathroom=st.number_input('Bathrooms',1,10,2)
balcony=st.number_input('Balconies (0 if unkown or none)',0,10,1)
floor_total=st.number_input('Total no of floors',1,200,5)
floor_no=st.number_input('Floor no(0=ground,-1 or -2=basement)',-2,200,1)

pool=st.checkbox('Overlooks pool')
park=st.checkbox('Overlooks park')
road=st.checkbox('Overlooks main road')
floor_ratio=0
area_missing=0

# Handling impossible values, if not calc floor ratio
if st.button('Predict price'):
    if floor_no>floor_total:
        st.error('Floor number cannot be more than floor totals')
        st.stop()
    if carpet_area>0 and carpet_area<100:
        st.error('Please enter at least 100sqft, or 0 if unknown')
        st.stop()

    floor_ratio=floor_no/floor_total

   
    if carpet_area==0:
        area_missing=1
        carpet_area=np.nan
    if balcony==0:
        balcony=np.nan

# Input table
input_data=pd.DataFrame([{
    'Carpet Area':carpet_area,'Bathroom':bathroom,'Balcony':balcony,'bhk':bhk,
    'has_pool':int(pool),'has_park':int(park),'Main_road':int(road),
    'floor_no':floor_no,'floor_total':floor_total,'floor_ratio':floor_ratio,
    'area_missing':area_missing,'location':location,'Transaction':transaction,'Furnishing':furnishing,
    'facing':facing,'Ownership':ownerships

}])

# Predict and show
price=np.expm1(model.predict(input_data))[0]

st.success('Estimated Price: Rs'+str(round(price)))
st.caption('For houses in India. Therefore Prices are in Indian rupees.')
st.caption('This is only an estimation based on listing prices')