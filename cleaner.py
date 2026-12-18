import pandas as pd
import numpy as np
try:
    file =r'C:\Users\student\fuel.csv'
    df = pd.read_cvs(file, sep = ',')
    print("Файл успешно загружен!")
except FileNotFoundError:
    print("Ошибка: Файл 'fuel.csv' не найден!")
    exit()
first_col = df.columns[0]
df = df[df[first_col].astype(str)!= '[YR2025]'].copy
df.columns = ['Indicator_Name', 'Indicator_Code', 'Country', 'Country_Code'] + list(df.columns[4:])
id_vars = ['Indicator_Name', 'Indicator_Code', 'Country', 'Country_Code'] 
value_vars = df.columns[4:]
df= df.reset_index(drop=True)
df_long = pd.melt(df, id_vars=id_vars, value_vars=value_vars, 
                  var_name='Year', value_name='Energy_Value')
df_long['Year'] = df_long['Year'].str.extract(r'(\d{4})').astype(int)
df_long['Energy_Value'] = pd.to_numeric(df_long['Energy_Value'], errors='coerce')
print("\nПропуски до очистки:")
print(df_long.isnull().sum())
df_clean = df_long.copy()
mean_values = df_clean.groupby('Year')['Energy_Value'].transform('mean')
df_clean['Energy_Value'] = df_clean['Energy_Value'].fillna(mean_values)
print("\nПропуски после очистки:")
print(df_clean.isnull().sum())
print("\nФинальный очищенный датафрейм:")
print(df_clean.head())
russia_data = df_clean[(df_clean['Country'] == 'Russian Federation')]
print("\nДанные по России:")
print(russia_data[['Country', 'Year', 'Energy_Value']].head())