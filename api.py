from fastapi import FastAPI
from pydantic import BaseModel,Field
import pandas as pd
import numpy as np
import joblib

app=FastAPI()
model=joblib.load('house_price_model.pkl')

class House(BaseModel):
    location:str
    transaction:str
    furnishing:str
    facing:str
    Ownership:str
    Carpet_area:float=Field(ge=0,le=10000)
    bhk:int=Field(ge=1,le=10)
    bathroom:int=Field(ge=1,le=10)
    balcony:int=Field(ge=0,le=10)
    floor_no:int=Field(ge=-2,le=200)
    floor_total:int=Field(ge=1,le=200)
    pool:bool
    park:bool
    road:bool


@app.post('/predict')
def predict(house:House):
    if house.floor_no>house.floor_total:
        return{'error':'Floor number is above total floors'}
    if 0<house.Carpet_area<100:
        return{'error':'Carpet area must be 0 or at least 100'}

    area=house.Carpet_area
    area_missing=0
    if area==0:
        area_missing=1
        area=np.nan

    balcony=house.balcony
    if balcony==0:
        balcony=np.nan

    data=pd.DataFrame([{
        'Carpet Area':area,'Bathroom':house.bathroom,
        'Balcony':balcony,'bhk':house.bhk,
        'has_pool':int(house.pool),'has_park':int(house.park),
        'Main_road':int(house.road),'floor_no':house.floor_no,
        'floor_total':house.floor_total,'floor_ratio':house.floor_no/house.floor_total,
        'area_missing':area_missing,'location':house.location,
        'Transaction':house.transaction,'Furnishing':house.furnishing,
        'facing':house.facing,'Ownership':house.Ownership
    }])

    price=np.expm1(model.predict(data))[0]
    return{'price_in_rupees':round(float(price))}      
