import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

try:
    df = pd.read_csv('fuel.csv', engine='python')
    print("Файл успешно прочитан")
except FileNotFoundError:
    print("ОШИБКА: файл fuel.csv не найден!")
    exit()

df = df.replace('..', np.nan)
df = df.dropna(subset=['Country Name'])

regions = ['World', 'Arab World', 'Caribbean small states', 'Central Europe and the Baltics',
           'Early-demographic dividend', 'East Asia & Pacific', 'Euro area', 'Europe & Central Asia',
           'European Union', 'Fragility, Conflict, and Violence (FCV) situations', 'Heavily indebted poor countries (HIPC)', 'High income', 'IBRD',
           'IDA blend', 'IDA only', 'IDA total', 'Late-demographic dividend', 'Latin America & Caribbean',
           'Least developed countries: UN classification', 'Low & middle income', 'Low income',
           'Lower middle income', 'Middle East, North Africa, Afghanistan & Pakistan', 'Middle income',
           'North America', 'Not classified', 'OECD members', 'Other small states', 'Pacific island small states',
           'Post-demographic dividend', 'Pre-demographic dividend', 'Small states', 'South Asia',
           'Sub-Saharan Africa', 'Upper middle income', 'Africa Eastern and Southern', 'Africa Western and Central']

# ИСПРАВЛЕНИЕ: исключаем регионы из основного df
df = df[~df['Country Name'].isin(regions)]

df = df[['Country Name', '1990 [YR1990]', '2000 [YR2000]']].dropna()
df['1990 [YR1990]'] = pd.to_numeric(df['1990 [YR1990]'], errors='coerce')
df['2000 [YR2000]'] = pd.to_numeric(df['2000 [YR2000]'], errors='coerce')
df = df.dropna()  # ИСПРАВЛЕНИЕ: убираем NaN после конвертации

df['Target'] = (df['1990 [YR1990]'] > 80).astype(int)
df['Log_1990'] = np.log1p(df['1990 [YR1990]'])
df['Trend'] = df['2000 [YR2000]'] - df['1990 [YR1990]']

def categorize(val):
    if val < 50:
        return 'Low'
    elif val <= 80:
        return 'Medium'
    else:
        return 'High'

df['Cat_1990'] = df['1990 [YR1990]'].apply(categorize)
df = pd.get_dummies(df, columns=['Cat_1990'], prefix='Cat', drop_first=True)

feat = ['2000 [YR2000]', 'Log_1990', 'Trend', 'Cat_Medium', 'Cat_High']
feat = [f for f in feat if f in df.columns]

X = df[feat]
y = df['Target']

print(f"Всего стран: {len(df)}")
print(f"Из них с высоким потреблением: {y.sum()}")
print(f"Из них с низким потреблением: {len(y)-y.sum()}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

mod = LogisticRegression(max_iter=1000)
mod.fit(X_train_scaled, y_train)
y_pr = mod.predict(X_test_scaled)

ac = accuracy_score(y_test, y_pr)
baseline = max(y.value_counts(normalize=True))
prec = precision_score(y_test, y_pr, zero_division=0)
rec = recall_score(y_test, y_pr, zero_division=0)
f1 = f1_score(y_test, y_pr, zero_division=0)

print("\nРезультаты на полном тесте")
print(f"Accuracy модели: {ac * 100:.1f}%")
print(f"Precision: {prec:.2f}")
print(f"Recall: {rec:.2f}")
print(f"F1-score: {f1:.2f}")
print(f"Baseline: {baseline * 100:.1f}%")

cm = confusion_matrix(y_test, y_pr)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Predicted 0', 'Predicted 1'],
            yticklabels=['Actual 0', 'Actual 1'])
plt.ylabel('Действительный класс')
plt.xlabel('Предсказанный класс')
plt.title('Confusion Matrix')
plt.show()

n_bootstraps = 1000
rng = np.random.RandomState(42)

acc_boot, prec_boot, rec_boot, f1_boot = [], [], [], []

for i in range(n_bootstraps):
    indices = rng.choice(range(len(y_test)), size=len(y_test), replace=True)

    y_test_boot = y_test.iloc[indices]
    y_pr_boot = y_pr[indices]

    # ИСПРАВЛЕНИЕ: добавлен zero_division=0 для всех метрик
    acc_boot.append(accuracy_score(y_test_boot, y_pr_boot))
    prec_boot.append(precision_score(y_test_boot, y_pr_boot, zero_division=0))
    rec_boot.append(recall_score(y_test_boot, y_pr_boot, zero_division=0))
    f1_boot.append(f1_score(y_test_boot, y_pr_boot, zero_division=0))

def ci(arr, alpha=0.95):
    p = ((1 - alpha) / 2) * 100
    lower = np.percentile(arr, p)
    upper = np.percentile(arr, 100 - p)
    return lower, upper

acc_mean, acc_ci = np.mean(acc_boot), ci(acc_boot)
prec_mean, prec_ci = np.mean(prec_boot), ci(prec_boot)
rec_mean, rec_ci = np.mean(rec_boot), ci(rec_boot)
f1_mean, f1_ci = np.mean(f1_boot), ci(f1_boot)

print("\nBootstrap-оценки (1000 повторений, 95% ДИ):")
print(f"Accuracy: {acc_mean:.3f} [{acc_ci[0]:.3f}, {acc_ci[1]:.3f}]")
print(f"Precision: {prec_mean:.3f} [{prec_ci[0]:.3f}, {prec_ci[1]:.3f}]")
print(f"Recall: {rec_mean:.3f} [{rec_ci[0]:.3f}, {rec_ci[1]:.3f}]")
print(f"F1-score: {f1_mean:.3f} [{f1_ci[0]:.3f}, {f1_ci[1]:.3f}]")

fig, axes = plt.subplots(2, 2, figsize=(12, 8))
axes[0, 0].hist(acc_boot, bins=30, color='skyblue', edgecolor='black')
axes[0, 0].set_title('Accuracy Distribution')
axes[0, 1].hist(prec_boot, bins=30, color='salmon', edgecolor='black')
axes[0, 1].set_title('Precision Distribution')
axes[1, 0].hist(rec_boot, bins=30, color='lightgreen', edgecolor='black')
axes[1, 0].set_title('Recall Distribution')
axes[1, 1].hist(f1_boot, bins=30, color='plum', edgecolor='black')
axes[1, 1].set_title('F1-score Distribution')
plt.tight_layout()
plt.show()
