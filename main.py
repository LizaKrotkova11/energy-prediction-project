import os
import re
import difflib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import warnings

warnings.filterwarnings('ignore')

CSV_PATH = 'fuel.csv'
MODEL_PATH = 'my_fuel_model.pkl'

OIL_PRICES = {
    2016: 43.7, 2017: 51.8, 2018: 71.3, 2019: 64.3,
    2020: 41.8, 2021: 70.9, 2022: 99.9, 2023: 82.5, 2024: 80.5
}
PRICE_ELASTICITY = 0.5


def load_data(filepath):
    print("1. Загрузка данных...")
    df = pd.read_csv(filepath)
    df = df[df['Series Code'].notna()]
    return df


def build_long(df):
    print("2. Разбор данных по регионам и годам...")
    year_cols = [c for c in df.columns if re.match(r'^\d{4} \[YR\d{4}\]$', c)]
    years = [int(c[:4]) for c in year_cols]
    records = []
    for _, row in df.iterrows():
        for col, yr in zip(year_cols, years):
            val = pd.to_numeric(row[col], errors='coerce')
            if pd.notna(val) and val != 0:
                records.append((row['Country Name'], yr, float(val)))
    return pd.DataFrame(records, columns=['region', 'year', 'value'])


def train_and_save(data):
    print("3. Обучение модели...")
    regions = sorted(data['region'].unique())
    region_to_id = {r: i for i, r in enumerate(regions)}

    data = data.copy()
    data['region_id'] = data['region'].map(region_to_id)

    X = data[['year', 'region_id']].values
    y = data['value'].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    print(f"   - MSE (ошибка): {mean_squared_error(y_test, preds):.2f}")
    print(f"   - R2 (качество): {r2_score(y_test, preds):.2f}")

    bundle = {
        'model': model,
        'region_to_id': region_to_id
    }
    joblib.dump(bundle, MODEL_PATH)
    print(f"   Модель сохранена в '{MODEL_PATH}'")
    return model, region_to_id


def load_saved_model():
    print("3. Загрузка сохранённой модели...")
    bundle = joblib.load(MODEL_PATH)
    return bundle['model'], bundle['region_to_id']


def calc_prices(demand_last, demand_future, future_years):
    py = np.array(list(OIL_PRICES.keys())).reshape(-1, 1)
    pv = np.array(list(OIL_PRICES.values()))

    reg = LinearRegression().fit(py, pv)
    base = reg.predict(future_years.reshape(-1, 1))

    delta_pct = (demand_future - demand_last) / demand_last * 100
    adjusted = base * (1 + PRICE_ELASTICITY * delta_pct / 100)

    return base, adjusted


def forecast_region(model, region_to_id, data, region, n_years=5):
    region_id = region_to_id[region]
    r = data[data['region'] == region].sort_values('year')

    years = r['year'].values
    values = r['value'].values

    future_years = np.arange(years.max() + 1, years.max() + 1 + n_years)
    X_future = np.column_stack([future_years, np.full(n_years, region_id)])

    demand_future = model.predict(X_future)
    base_price, adj_price = calc_prices(values[-1], demand_future, future_years)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 12), sharex=True)

    ax1.plot(years, values, label='Спрос: факт', marker='o', color='blue')
    ax1.plot(future_years, demand_future, label='Спрос: прогноз',
             marker='s', linestyle='--', color='orange')
    ax1.set_ylabel('% от общего потребления энергии')
    ax1.set_title(f'Прогноз спроса и цен для {region}')
    ax1.legend()
    ax1.grid(True)

    ax2.plot(list(OIL_PRICES.keys()), list(OIL_PRICES.values()),
             label='Цена Brent: факт', marker='o', color='blue')
    ax2.plot(future_years, base_price, label='Цена: базовый тренд',
             linestyle='--', color='orange')
    ax2.plot(future_years, adj_price, label='Цена: с учётом спроса',
             marker='s', linestyle='--', color='red')
    ax2.set_xlabel('Год')
    ax2.set_ylabel('$ за баррель')
    ax2.legend()
    ax2.grid(True)

    plt.show()

    print(f"\nРасчёт для {region}:")
    print(f"  {'Год':<6}{'Спрос, %':<12}{'Цена, $ (тренд)':<20}{'Цена, $ (со спросом)':<20}")
    for yr, d, b, a in zip(future_years, demand_future, base_price, adj_price):
        print(f"  {yr:<6}{d:<12.2f}{b:<20.2f}{a:<20.2f}")


def show_regions(region_to_id, page=1, per_page=30):
    names = sorted(region_to_id)
    total_pages = (len(names) + per_page - 1) // per_page
    page = max(1, min(page, total_pages))
    start = (page - 1) * per_page

    print(f"\nСписок регионов (страница {page} из {total_pages}):")
    for i, name in enumerate(names[start:start + per_page], start + 1):
        print(f"  {i}. {name}")

    print("\nВведите номер региона, часть названия, 'next'/'prev' — листать, 'exit' — выход")
    return page, total_pages


def resolve_input(query, region_to_id, current_page):
    names = sorted(region_to_id)

    if query == 'next':
        return None, min(current_page + 1, (len(names) + 29) // 30)

    if query == 'prev':
        return None, max(1, current_page - 1)

    if query.isdigit():
        num = int(query)
        if 1 <= num <= len(names):
            return names[num - 1], current_page
        print(f"Нет региона с номером {num}. Введите номер от 1 до {len(names)}.")
        return None, current_page

    exact = [r for r in names if r.lower() == query.lower()]
    if exact:
        return exact[0], current_page

    matches = difflib.get_close_matches(query, names, n=5, cutoff=0.4)
    if not matches:
        print("Ничего не найдено. Попробуйте другую часть названия.")
        return None, current_page

    print("Возможно, вы имели в виду:")
    for i, m in enumerate(matches, 1):
        print(f"  {i}. {m}")

    choice = input("Введите номер или точное название: ").strip()

    if choice.isdigit() and 1 <= int(choice) <= len(matches):
        return matches[int(choice) - 1], current_page

    lower_map = {r.lower(): r for r in names}
    if choice.lower() in lower_map:
        return lower_map[choice.lower()], current_page

    print("Не понял выбор, попробуйте ещё раз.")
    return None, current_page


def main():
    if os.path.exists(MODEL_PATH):
        model, region_to_id = load_saved_model()
    else:
        df = load_data(CSV_PATH)
        long_df = build_long(df)
        model, region_to_id = train_and_save(long_df)

    df = load_data(CSV_PATH)
    long_df = build_long(df)

    page = 1
    while True:
        page, total = show_regions(region_to_id, page)
        query = input("> ").strip()

        if query.lower() in ('exit', 'quit', 'q'):
            break

        region, new_page = resolve_input(query, region_to_id, page)
        page = new_page

        if region:
            forecast_region(model, region_to_id, long_df, region)
            break


if __name__ == "__main__":
    main()