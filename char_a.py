import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

try:
    df = pd.read_csv('fuel.csv', engine='python')
    print("Файл успешно прочитан!")
except FileNotFoundError:
    print("ОШИБКА: Файл fuel.csv не найден!")
    exit()

df = df.dropna(subset=['Country Name'])
df = df.replace('..', np.nan)
user_year = input("Введите интересующий год(от 1990 до 2025)").strip()
year_col =f"{user_year} [YR{user_year}]"
df[year_col] = pd.to_numeric(df[year_col], errors='coerce')
regions = ['World', 'Arab World', 'Caribbean small states', 'Central Europe and the Baltics', 
           'Early-demographic dividend', 'East Asia & Pacific', 'Euro area', 'Europe & Central Asia', 
           'European Union', 'Fragility, Conflict, and Violence (FCV) situations',   'Heavily indebted poor countries (HIPC)', 'High income', 'IBRD only', 'IDA & IBRD total', 
           'IDA blend', 'IDA only', 'IDA total', 'Late-demographic dividend', 'Latin America & Caribbean', 
           'Least developed countries: UN classification', 'Low & middle income', 'Low income', 
           'Lower middle income', 'Middle East, North Africa, Afghanistan & Pakistan', 'Middle income', 
           'North America', 'Not classified', 'OECD members', 'Other small states', 'Pacific island small states', 
           'Post-demographic dividend', 'Pre-demographic dividend', 'Small states', 'South Asia', 
           'Sub-Saharan Africa', 'Upper middle income', 'Africa Eastern and Southern', 'Africa Western and Central']

df_countries = df[~df['Country Name'].isin(regions)]
df_countries = df_countries.dropna(subset=[year_col])

if len(df_countries) > 0:

    top_20 = df_countries.sort_values(by=year_col, ascending=False).head(20)
    
    plt.figure(figsize=(12, 6)) 
    plt.bar(top_20['Country Name'], top_20[year_col], color='teal', edgecolor='black')
    
    plt.title('Топ-20  стран по потреблению топлива (1990)', fontsize=14)
    plt.xlabel('Страна', fontsize=12)
    plt.ylabel('Потребление (% от общего)', fontsize=12)
    
    plt.xticks(rotation=45, ha='right')
    plt.grid(axis='y', alpha=0.5)
     
    plt.tight_layout()
    plt.savefig('my_bar_chart.png', dpi=300) 

    
    plt.show()
else:
    print("\nДанных для графика нет.")
