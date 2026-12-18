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
    plt.figure(figsize= (10,6))
    data_to_plot =df_countries[year_col].tolist()
    box = plt.boxplot(data_to_plot, vert = True, patch_artist = True, widths=0.5)
    for patch in box['boxes']:
        patch.set_facecolor('blue')
    plt.title('Топ-20  стран по потреблению топлива (1990)', fontsize=12)
    plt.xlabel('Страна', fontsize=12)
    plt.ylabel('Потребление (% от общего)', fontsize=12)
    plt.xticks([1], ['Все страны'])
    plt.grid(axis='y', alpha=0.5, linestyle='--')
    plt.tight_layout()
    plt.savefig('my_bar_chart.png', dpi=300) 
    plt.show()
else:
    print("\nДанных для графика нет. Возможно, в файле другие названия столбцов.")
