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
year_col = '1990 [YR1990]'
df[year_col] = pd.to_numeric(df[year_col], errors='coerce')

regions = ['World', 'Arab World', 'Caribbean small states', 'Central Europe and the Baltics', 
           'Early-demographic dividend', 'East Asia & Pacific', 'Euro area', 'Europe & Central Asia',
           'European Union', 'Fragility, Conflict, and Violence (FCV) situations', 
           'Heavily indebted poor countries (HIPC)', 'High income', 'IBRD only', 'IDA & IBRD total', 
           'IDA blend', 'IDA only', 'IDA total', 'Late-demographic dividend', 'Latin America & Caribbean', 
           'Least developed countries: UN classification', 'Low & middle income', 'Low income', 
           'Lower middle income', 'Middle East, North Africa, Afghanistan & Pakistan', 'Middle income', 
           'North America', 'Not classified', 'OECD members', 'Other small states', 'Pacific island small states', 
           'Post-demographic dividend', 'Pre-demographic dividend', 'Small states', 'South Asia', 
           'Sub-Saharan Africa', 'Upper middle income', 'Africa Eastern and Southern', 'Africa Western and Central']

df_countries = df[~df['Country Name'].isin(regions)]
df_countries = df_countries.dropna(subset=[year_col])

print(f"\nНайдено стран с данными за 1990 год: {len(df_countries)}")
print("\nПервые 5 строк для проверки:")
print(df_countries[['Country Name', year_col]].head())

if len(df_countries) > 0:
    plt.figure(figsize=(10, 6))
    data_to_plot = df_countries[year_col].tolist() 
    
    plt.hist(data_to_plot, bins=20, color='teal', edgecolor='black', alpha=0.7)
    plt.title('Распределение потребления топлива (1990)')
    plt.savefig('my_histogram.png', dpi=300) 
    
    plt.show()
else:
    print("\nДанных для графика нет. Возможно, в файле другие названия столбцов.")
