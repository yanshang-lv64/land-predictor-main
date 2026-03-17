# -*- coding: utf-8 -*-
"""
城市空闲土地改造类型预测系统
基于多分类Logit模型
"""
from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import joblib
import os
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV

app = Flask(__name__)

# 加载训练好的模型
MODEL_PATH = os.path.join(os.path.dirname(__file__), 'models', 'logit_model.pkl')
model = None

def load_model():
    global model
    if os.path.exists(MODEL_PATH):
        try:
            model = joblib.load(MODEL_PATH)
        except:
            print("模型加载失败，重新训练...")
            train_model()
            model = joblib.load(MODEL_PATH)
    else:
        # 如果模型不存在，先训练
        train_model()
        model = joblib.load(MODEL_PATH)

def train_model():
    """训练多分类Logit模型 - 增强版（One-Hot + GridSearch）"""
    import warnings
    warnings.filterwarnings('ignore')
    
    # 读取数据 - 优先从项目目录读取
    data_path = os.path.join(os.path.dirname(__file__), 'data.xlsx')
    if not os.path.exists(data_path):
        data_path = os.path.join(os.path.dirname(__file__), '..', '城市空闲土地数据.xlsx')
    df = pd.read_excel(data_path)
    
    # 获取列名
    cols = df.columns.tolist()
    terrain_col = cols[2]   # 地形类型
    traffic_col = cols[3]   # 交通通达度
    pop_col = cols[4]       # 人口密度
    gdp_col = cols[5]       # GDP密度
    plan_col = cols[6]      # 规划属性
    land_col = cols[7]      # 土地利用类型（目标变量）
    
    # 特征列定义
    feature_cols = [terrain_col, traffic_col, pop_col, gdp_col, plan_col]
    
    # 清洗数据
    df_clean = df[feature_cols + [land_col]].dropna()
    
    X = df_clean[feature_cols]
    y = df_clean[land_col].values
    
    print(f"训练样本数: {len(y)}")
    
    # 定义预处理管道
    # 所有特征都当作分类变量进行One-Hot编码，因为它们本质上是离散的等级（1,2,3）
    # 这能帮助线性模型捕捉非线性关系
    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(handle_unknown='ignore'), feature_cols)
        ]
    )
    
    # 定义完整的处理管道
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('scaler', StandardScaler(with_mean=False)), # 稀疏矩阵需要with_mean=False
        ('classifier', LogisticRegression(max_iter=2000))
    ])
    
    # 定义超参数搜索空间
    param_grid = {
        'classifier__C': [0.01, 0.1, 1, 10, 100],  # 正则化强度
        'classifier__solver': ['lbfgs', 'newton-cg'], # 求解器
        'classifier__class_weight': [None, 'balanced'] # 类别权重
    }
    
    # 网格搜索 - 寻找最佳参数
    grid_search = GridSearchCV(
        pipeline, 
        param_grid, 
        cv=5,               # 5折交叉验证
        scoring='accuracy', # 评价指标
        n_jobs=-1
    )
    
    print("开始模型调优（GridSearch）...")
    grid_search.fit(X, y)
    
    print(f"最佳参数: {grid_search.best_params_}")
    print(f"最佳交叉验证准确率: {grid_search.best_score_:.2%}")
    print(f"全样本准确率: {grid_search.score(X, y):.2%}")
    
    # 保存最佳模型
    model_data = {
        'model': grid_search.best_estimator_,
        'feature_cols': feature_cols  # 保存特征列名，用于预测时构建DataFrame
    }
    
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
    joblib.dump(model_data, MODEL_PATH)
    print(f"优化后的模型已保存到 {MODEL_PATH}")

# 输入值映射函数
def convert_terrain(terrain_text):
    """地形类型转换"""
    terrain_map = {
        '山地': 1, '丘陵': 2, '平原': 3
    }
    return terrain_map.get(terrain_text, 3)

def convert_traffic(traffic_text):
    """交通通达度转换 - 根据距离"""
    try:
        # 尝试解析数字
        distance = float(traffic_text.replace('km', '').replace('公里', '').strip())
        if distance > 3:
            return 1  # 较远
        elif distance >= 1:
            return 2  # 中等
        else:
            return 3  # 较近
    except:
        # 文本描述
        if '远' in traffic_text or '>3' in traffic_text:
            return 1
        elif '近' in traffic_text or '<1' in traffic_text or '<=1' in traffic_text:
            return 3
        else:
            return 2

def convert_population(pop_text):
    """人口密度转换 - 万人/平方公里"""
    try:
        # 解析数字
        pop = float(pop_text.replace('万人/平方公里', '').replace('万', '').strip())
        if pop < 0.5:
            return 1  # 低密度
        elif pop < 1:
            return 2  # 中密度
        else:
            return 3  # 高密度
    except:
        if '低' in pop_text or '<0.5' in pop_text:
            return 1
        elif '高' in pop_text or '>=1' in pop_text:
            return 3
        else:
            return 2

def convert_gdp(gdp_text):
    """GDP密度转换 - 亿元/平方公里"""
    try:
        # 解析数字
        gdp = float(gdp_text.replace('亿元/平方公里', '').replace('亿', '').strip())
        if gdp < 1:
            return 1  # 低
        elif gdp < 5:
            return 2  # 中
        else:
            return 3  # 高
    except:
        if '低' in gdp_text or '<1' in gdp_text:
            return 1
        elif '高' in gdp_text or '>=5' in gdp_text:
            return 3
        else:
            return 2

def convert_planning(plan_text):
    """规划属性转换"""
    plan_map = {
        '仅生态保护': 1, '生态保护': 1,
        '限制工业': 2,
        '允许商业开发': 3, '商业开发': 3, '允许开发': 3
    }
    for key, value in plan_map.items():
        if key in plan_text:
            return value
    return 3

# 输出结果映射
LAND_TYPE_MAP = {
    1: {'name': '商业用地', 'description': '适合发展商业综合体、购物中心、办公楼等', 'color': '#e74c3c', 'icon': 'fa-building'},
    2: {'name': '文旅用地', 'description': '适合发展文化旅游、主题公园、历史街区等', 'color': '#3498db', 'icon': 'fa-landmark'},
    3: {'name': '生态用地', 'description': '适合进行生态修复、建设公园绿地、湿地保护等', 'color': '#27ae60', 'icon': 'fa-leaf'},
    4: {'name': '产业用地', 'description': '适合发展科技园区、产业基地、物流中心等', 'color': '#9b59b6', 'icon': 'fa-industry'}
}

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        
        # 获取输入并转换
        terrain = convert_terrain(data.get('terrain', '平原'))
        traffic = convert_traffic(data.get('traffic', '2km'))
        population = convert_population(data.get('population', '0.5'))
        gdp = convert_gdp(data.get('gdp', '2'))
        planning = convert_planning(data.get('planning', '允许商业开发'))
        
        # 构造DataFrame以匹配Pipeline输入
        # 必须使用与训练时完全相同的列名
        feature_cols = model['feature_cols']
        input_data = pd.DataFrame([[terrain, traffic, population, gdp, planning]], columns=feature_cols)
        
        # 预测 (Pipeline会自动处理预处理和预测)
        prediction = model['model'].predict(input_data)[0]
        probabilities = model['model'].predict_proba(input_data)[0]
        
        # 获取所有类别的概率
        classes = model['model'].classes_
        prob_dict = {}
        for cls, prob in zip(classes, probabilities):
            land_info = LAND_TYPE_MAP.get(int(cls), {'name': f'类型{cls}'})
            prob_dict[land_info['name']] = round(prob * 100, 1)
        
        # 主结果
        result = LAND_TYPE_MAP.get(int(prediction), {'name': '未知类型', 'description': '', 'color': '#95a5a6', 'icon': 'fa-question'})
        
        return jsonify({
            'success': True,
            'prediction': result['name'],
            'description': result['description'],
            'color': result['color'],
            'icon': result['icon'],
            'probabilities': prob_dict,
            'input_converted': {
                '地形类型': terrain,
                '交通通达度': traffic,
                '人口密度': population,
                'GDP密度': gdp,
                '规划属性': planning
            }
        })
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': str(e)
        })

if __name__ == '__main__':
    load_model()
    print("=" * 50)
    print("城市空闲土地改造类型预测系统")
    print("请访问: http://127.0.0.1:5000")
    print("=" * 50)
    app.run(debug=True, host='0.0.0.0', port=5000)
else:
    # 部署环境自动加载模型
    load_model()
