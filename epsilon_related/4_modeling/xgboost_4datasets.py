import pandas as pd
import numpy as np
import xgboost
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

DATA_DIR = '../2_feat_engineering'

DATASETS = [
    'descriptor_performance_gt_01_corr_09.csv',
    'descriptor_performance_gt_01_corr_098.csv',
    'descriptor_performance_gt_005_corr_095.csv',
    'descriptor_performance_gt_015_corr_095.csv',
]

results = []

for csv_name in DATASETS:
    input_file = f'{DATA_DIR}/{csv_name}'
    print('=' * 70)
    print(f'数据集: {csv_name}')
    data = pd.read_csv(input_file)

    X = data.iloc[:, :-1]
    y = data.iloc[:, -1]
    print(f'特征维度: {X.shape[1]}')

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=2
    )
    print(f'训练集: {X_train.shape}, 测试集: {X_test.shape}')

    model = xgboost.XGBRegressor(
        n_estimators=50, max_depth=5, learning_rate=0.1, random_state=42
    )
    model.fit(X_train, y_train)

    train_r2 = model.score(X_train, y_train)
    train_rmse = np.sqrt(mean_squared_error(y_train, model.predict(X_train)))
    test_r2 = model.score(X_test, y_test)
    test_rmse = np.sqrt(mean_squared_error(y_test, model.predict(X_test)))

    print(f'train R^2 : {train_r2}')
    print(f'train rmse: {train_rmse}')
    print(f'test  R^2 : {test_r2}')
    print(f'test  rmse: {test_rmse}')

    results.append({
        'dataset': csv_name,
        'n_features': X.shape[1],
        'train_r2': train_r2,
        'train_rmse': train_rmse,
        'test_r2': test_r2,
        'test_rmse': test_rmse,
    })

print('=' * 70)
print('汇总:')
result_df = pd.DataFrame(results)
print(result_df.to_string(index=False))
result_df.to_csv('xgboost_4datasets_results.csv', index=False)
print('\n已保存: xgboost_4datasets_results.csv')
