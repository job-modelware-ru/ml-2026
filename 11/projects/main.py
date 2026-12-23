import pandas as pd
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import json
from pathlib import Path
import math
from datetime import datetime
import joblib
import numpy as np

app = FastAPI()

base_dir = Path(__file__).resolve().parent
templates = Jinja2Templates(directory=str(base_dir / "templates"))
json_path = base_dir / "files" / "cars_data.json"

with json_path.open("r", encoding="utf-8") as f:
    cars_data = json.load(f)

vehicle_make_s = cars_data['d_cars_for_prod']

json_path = base_dir / "files" / "const_data.json"
with json_path.open("r", encoding="utf-8") as f:
    const_data = json.load(f)

model_path = base_dir / "files" / "model.pkl"
model = joblib.load(model_path)


def construct_df(data):
    data = pd.DataFrame(dict(data), index=[0])
    data = data.rename(columns={'mark': 'vehicle_make', 'model': 'vehicle_model', 'veh_pow_hp': 'vehicle_power_hp',
                                'own_reg': 'owner_region', 'insur_reg': 'insurant_region', 'age': 'drivers_age_min',
                                'experience': 'drivers_experience_max',
                                'mileage': 'vehicle_mileage', 'year': 'vehicle_manufacture_year',
                                'engine_volume': 'vehicle_engine_volume'})

    data['policy_start_year'] = int(datetime.now().year)
    data['policy_start_month'] = int(datetime.now().month)
    data['sum_insured'] = const_data['sum_insured'][str(data['vehicle_make'].iloc[0])][
        str(data['vehicle_model'].iloc[0])]
    data['policy_region_year_judicial_to_nonjudicial_expenses_ratio'] = \
        const_data['policy_region_year_judicial_to_nonjudicial_expenses_ratio'][data['owner_region'].iloc[0]]
    data['vehicle_level'] = const_data['vehicle_level'][data['vehicle_make'].iloc[0]]
    data['policy_region_year_accident_severity'] = const_data['policy_region_year_accident_severity'][
        data['owner_region'].iloc[0]]
    data['policy_start_week'] = datetime.now().isocalendar().week
    data['policy_end_week'] = (
            pd.Timestamp.now() + pd.to_timedelta(data['policy_long'], unit='D')).dt.isocalendar().week.astype(int)
    data['policy_region_calculation'] = const_data['policy_region_calculation'][data['owner_region'].iloc[0]]
    data['count_accident'] = 0
    data['drivers_group_green_count'] = const_data['drivers_group_green_count']
    data['vehicle_count_mean_damage_points'] = const_data['vehicle_count_mean_damage_points']

    data['vehicle_make'] = data['vehicle_make'].map(cars_data['vehicle_make']).fillna(cars_data['vehicle_make_fillna'])
    data['vehicle_model'] = data['vehicle_model'].map(cars_data['vehicle_model']).fillna(
        cars_data['vehicle_model_fillna'])
    data['owner_region'] = data['owner_region'].map(cars_data['owner_region']).fillna(cars_data['owner_reg_fillna'])
    data['insurant_region'] = data['insurant_region'].map(cars_data['insurant_region']).fillna(
        cars_data['insurant_region_fillna'])
    data['vehicle_level'] = data['vehicle_level'].map(cars_data['vehicle_level']).fillna(
        cars_data['vehicle_level_fillna'])

    data['region_risk_interacrion'] = data['insurant_region'] * data['policy_region_calculation']
    data['mileage_per_year'] = data['vehicle_mileage'] / (data['policy_start_year'] - data['vehicle_manufacture_year'])
    data['insured_value_indicator'] = data['sum_insured'] / data['vehicle_power_hp']
    data['power_density'] = data['vehicle_power_hp'] / data['vehicle_engine_volume']
    data['vehicle_mileage_flag'] = 0

    return data


def predict_func(data):
    if hasattr(model, "feature_names_in_"):
        data = data[list(model.feature_names_in_)]
    elif hasattr(model, "feature_names_"):
        data = data[list(model.feature_names_)]

    pred = np.expm1(model.predict(data)[0])
    return float(pred)



@app.get("/", response_class=HTMLResponse)
async def get_form(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"categories": list(vehicle_make_s.keys())}
    )


# 2. API-эндпоинт для получения списка моделей по выбранной марке
@app.get("/get-models/{marks}")
async def get_models(marks: str):
    mark_info = vehicle_make_s.get(marks, {})
    models = list(mark_info.get('vehicle_model', {}).keys())
    return {"models": models}

@app.get("/get-models/{marks}/get_years/{model}")
async def get_years(marks: str, model: str):
    raw_years = vehicle_make_s[marks]['vehicle_model'][model]['vehicle_manufacture_year']
    years = sorted(set(raw_years), reverse=True)
    return {"years": years}


@app.get("/get-models/{marks}/{model}/options")
async def get_other_data(marks: str, model: str):
    def clean(values):
        # отбрасываем NaN, приводим к float и дедуплицируем
        return sorted({float(v) for v in values if not (isinstance(v, float) and math.isnan(v))})

    engine_volume = clean(vehicle_make_s[marks]['vehicle_model'][model]['vehicle_engine_volume'])
    veh_pow_hp = clean(vehicle_make_s[marks]['vehicle_model'][model]['vehicle_power_hp'])
    insur_reg = list(cars_data['insurant_region'].keys())
    own_reg = list(cars_data['owner_region'].keys())
    return {"engine_volume": engine_volume, "veh_pow_hp": veh_pow_hp, 'own_reg':own_reg, 'insur_reg':insur_reg}


@app.get("/get-user-params")
async def get_user_params():
    # Универсальный вариант — задаём границы на основе логики страховых/оценочных данных:
    age_range = list(range(18, 101))          # возраст 18–100 лет
    experience_range = list(range(0, 71))      # стаж 0–70 лет
    mileage_range = list(range(0, 500001, 5000))  # пробег с шагом 5000 км, до 500 000
    franchise_sum = [0, 5000, 10000, 15000, 20000, 30000, 50000]
    policy_long = [1, 2, 3, 4, 5]

    return {
        'policy_long':policy_long*365,
        "age": age_range,
        "experience": experience_range,
        "mileage": mileage_range,
        "franchise_sum": franchise_sum
    }



@app.post("/predict")
async def predict_car(request: Request):
    data = await request.json()
    data_for_predict = construct_df(data)
    res = predict_func(data_for_predict)

    if res:
        return {"predicted_price": round(res,2)}
    else:
        return {"predicted_price": 0}
