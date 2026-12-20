"""
==========================================
စပါးရောဂါနှင့် ဖျက်ပိုးခန့်မှန်းခြင်း - မော်ဒယ်လေ့ကျင့်ခြင်း
Dataset: myanmar_rice_pest_disease_dataset.csv
Classes: ရောဂါ (၁၄) မျိုး + ဖျက်ပိုး (၁၂) မျိုး = ၂၆ မျိုး
==========================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, 
    f1_score, confusion_matrix, classification_report
)
import joblib
import os

print("=" * 60)
print("  စပါးရောဂါနှင့် ဖျက်ပိုးခန့်မှန်းခြင်း - မော်ဒယ်လေ့ကျင့်ခြင်း")
print("=" * 60)

# ==================== ၁။ ဒေတာဖတ်ခြင်း ====================
print("\n📂 ၁။ ဒေတာဖိုင်ကို ဖတ်နေသည်...")

# Dataset အသစ်ကို ဖတ်မယ်
df = pd.read_csv('dataset/myanmar_rice_pest_disease_dataset.csv')

print(f"✅ ဒေတာစုစုပေါင်း: {len(df)} ခု")
print(f"✅ ကော်လံအရေအတွက်: {len(df.columns)} ခု")

print(f"\n📊 Category အလိုက်:")
print(df['category'].value_counts())

print(f"\n📊 Problem Type အလိုက်:")
print(df['problem_type'].value_counts())

# ==================== ၂။ ဒေတာသန့်ရှင်းရေး ====================
print(f"\n🧹 ၂။ ဒေတာသန့်ရှင်းရေး...")

missing = df.isnull().sum()
if missing.sum() > 0:
    print("လစ်လပ်ဒေတာ တွေ့ရှိ၊ ဖြည့်စွက်နေသည်...")
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col].fillna(df[col].mode()[0], inplace=True)
        else:
            df[col].fillna(df[col].mean(), inplace=True)
else:
    print("✅ လစ်လပ်ဒေတာ မရှိပါ")

# ==================== ၃။ Visualization ====================
print(f"\n📊 ၃။ Visualization ပြုလုပ်နေသည်...")

if not os.path.exists('static'):
    os.makedirs('static')

# Problem Type Distribution
plt.figure(figsize=(20, 10))
problem_counts = df['problem_type'].value_counts()
colors = plt.cm.Set3(range(len(problem_counts)))
bars = plt.bar(problem_counts.index, problem_counts.values, color=colors)
plt.title('စပါးရောဂါနှင့် ဖျက်ပိုးဖြစ်ပွားမှု ပမာဏ (၂၆ မျိုး)', fontsize=16, fontweight='bold')
plt.xlabel('အမည်', fontsize=12)
plt.ylabel('ဒေတာအရေအတွက်', fontsize=12)
plt.xticks(rotation=90, ha='right', fontsize=8)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('static/disease_distribution.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ disease_distribution.png")

# Category Pie Chart
plt.figure(figsize=(8, 8))
category_counts = df['category'].value_counts()
plt.pie(category_counts.values, labels=category_counts.index, autopct='%1.1f%%', 
        colors=['#4CAF50', '#FF9800'], startangle=90, explode=(0.02, 0.02))
plt.title('ရောဂါ vs ဖျက်ပိုး အချိုး', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('static/category_pie.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ category_pie.png")

# ==================== ၄။ Feature Encoding ====================
print(f"\n🔢 ၄။ Feature Encoding လုပ်ဆောင်နေသည်...")

# symptom_description ကိုပါ feature အဖြစ်ထည့်ပြီး 
# ပိုမိုကောင်းမွန်တဲ့ ခန့်မှန်းမှုအတွက် text feature ကို ထည့်သွင်းစဉ်းစားမယ်
feature_columns = [
    'leaf_color', 'spot_shape', 'spot_color', 'leaf_drying',
    'stem_condition', 'panicle_condition', 'growth_stage',
    'weather_condition', 'symptom_description'
]

target_column = 'problem_type'

X = df[feature_columns].copy()
y = df[target_column].copy()

encoders = {}
for col in feature_columns:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col].astype(str))
    encoders[col] = le
    print(f"  ✓ {col}: {len(le.classes_)} မျိုး")

problem_encoder = LabelEncoder()
y_encoded = problem_encoder.fit_transform(y)

print(f"\n✅ စုစုပေါင်း အတန်းအစား: {len(problem_encoder.classes_)} မျိုး")
print(f"   (ရောဂါ {len([c for c in problem_encoder.classes_ if c in df[df['category']=='ရောဂါ']['problem_type'].unique()])} မျိုး + ဖျက်ပိုး {len([c for c in problem_encoder.classes_ if c in df[df['category']=='ဖျက်ပိုး']['problem_type'].unique()])} မျိုး)")

# ==================== ၅။ Train-Test Split ====================
print(f"\n✂️ ၅။ Train-Test Split...")

X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
)

print(f"✅ Training: {X_train.shape[0]} ခု")
print(f"✅ Testing:  {X_test.shape[0]} ခု")

# ==================== ၆။ မော်ဒယ်လေ့ကျင့် ====================
print(f"\n🤖 ၆။ မော်ဒယ် ၄ မျိုး လေ့ကျင့်နေသည်...")

# Parameters တွေကို ပိုမိုကောင်းမွန်အောင် ချိန်ညှိထားသည်
models = {
    'Decision Tree': DecisionTreeClassifier(random_state=42, max_depth=20, min_samples_split=5),
    'Random Forest': RandomForestClassifier(n_estimators=200, random_state=42, max_depth=20, min_samples_split=5),
    'Naive Bayes': GaussianNB(),
    'SVM': SVC(kernel='rbf', random_state=42, probability=True, C=10, gamma='scale')
}

results = {}

for name, model in models.items():
    print(f"  ⏳ {name} လေ့ကျင့်နေသည်...")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    
    results[name] = {
        'model': model,
        'accuracy': acc,
        'precision': prec,
        'recall': rec,
        'f1_score': f1,
        'y_pred': y_pred
    }
    
    print(f"     ✅ Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}")

# ==================== ၇။ အကောင်းဆုံးမော်ဒယ် ====================
best_model_name = max(results, key=lambda x: results[x]['accuracy'])
best_model = results[best_model_name]['model']
best_y_pred = results[best_model_name]['y_pred']

print(f"\n🏆 အကောင်းဆုံးမော်ဒယ်: {best_model_name}")
print(f"   Accuracy: {results[best_model_name]['accuracy']*100:.2f}%")

# ==================== ၈။ Model Comparison Chart ====================
plt.figure(figsize=(12, 7))
model_names = list(results.keys())
x = np.arange(len(model_names))
width = 0.2

accuracies = [results[m]['accuracy'] for m in model_names]
precisions = [results[m]['precision'] for m in model_names]
recalls = [results[m]['recall'] for m in model_names]
f1_scores = [results[m]['f1_score'] for m in model_names]

bars1 = plt.bar(x - 1.5*width, accuracies, width, label='Accuracy', color='#2E86AB')
bars2 = plt.bar(x - 0.5*width, precisions, width, label='Precision', color='#A23B72')
bars3 = plt.bar(x + 0.5*width, recalls, width, label='Recall', color='#F18F01')
bars4 = plt.bar(x + 1.5*width, f1_scores, width, label='F1-Score', color='#C73E1D')

# Add value labels on bars
for bars in [bars1, bars2, bars3, bars4]:
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{height:.2f}', ha='center', va='bottom', fontsize=8, rotation=0)

plt.xlabel('Model', fontsize=12)
plt.ylabel('Score', fontsize=12)
plt.title('Model Performance Comparison (၂၆ မျိုး)', fontsize=14, fontweight='bold')
plt.xticks(x, model_names)
plt.legend(loc='lower right')
plt.ylim(0, 1.1)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.savefig('static/model_comparison.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ model_comparison.png")

# ==================== ၉။ Confusion Matrix ====================
plt.figure(figsize=(24, 20))
cm = confusion_matrix(y_test, best_y_pred)

# Heatmap ကို ပိုပြီးဖတ်ရလွယ်အောင် ပြင်ဆင်ထားသည်
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=problem_encoder.classes_,
            yticklabels=problem_encoder.classes_,
            annot_kws={'size': 7})
plt.title(f'Confusion Matrix - {best_model_name} (၂၆ မျိုး)', fontsize=16, fontweight='bold')
plt.xlabel('Predicted', fontsize=12)
plt.ylabel('Actual', fontsize=12)
plt.xticks(rotation=90, ha='right', fontsize=7)
plt.yticks(rotation=0, fontsize=7)
plt.tight_layout()
plt.savefig('static/confusion_matrix.png', dpi=150, bbox_inches='tight')
plt.close()
print("✅ confusion_matrix.png")

# ==================== ၁၀။ Classification Report ====================
print(f"\n📋 Classification Report - {best_model_name}:")
print("=" * 70)
print(classification_report(y_test, best_y_pred, target_names=problem_encoder.classes_, zero_division=0))

# ==================== ၁၁။ သိမ်းဆည်း ====================
print(f"\n💾 သိမ်းဆည်းနေသည်...")

if not os.path.exists('model'):
    os.makedirs('model')

joblib.dump(best_model, 'model/rice_disease_model.pkl')
joblib.dump(encoders, 'model/encoders.pkl')
joblib.dump(problem_encoder, 'model/disease_encoder.pkl')

# Disease info သိမ်း
problem_info = df[['problem_type', 'category', 'likely_cause', 'recommended_management']].drop_duplicates()
problem_info.to_csv('model/disease_info.csv', index=False, encoding='utf-8-sig')

# Save feature columns for inference
feature_cols = feature_columns
joblib.dump(feature_cols, 'model/feature_columns.pkl')

print("✅ model/rice_disease_model.pkl")
print("✅ model/encoders.pkl")
print("✅ model/disease_encoder.pkl")
print("✅ model/disease_info.csv")
print("✅ model/feature_columns.pkl")

# ==================== ၁၂။ Class Distribution in Test Set ====================
print(f"\n📊 စမ်းသပ်ဒေတာအတွင်း အတန်းအစားများ:")
test_class_counts = pd.Series(y_test).value_counts().sort_index()
for idx, count in test_class_counts.items():
    class_name = problem_encoder.classes_[idx]
    print(f"   {class_name}: {count} ခု")

# ==================== ရလဒ်အကျဉ်းချုပ် ====================
print(f"\n{'=' * 70}")
print(f"📊 နောက်ဆုံးရလဒ် - {best_model_name}")
print(f"{'=' * 70}")
print(f"\n{'Model':<20} {'Accuracy':<12} {'Precision':<12} {'Recall':<12} {'F1-Score':<12}")
print("-" * 68)
for name in model_names:
    r = results[name]
    print(f"{name:<20} {r['accuracy']:<12.4f} {r['precision']:<12.4f} {r['recall']:<12.4f} {r['f1_score']:<12.4f}")

print(f"\n📈 အတန်းအစား အရေအတွက်: {len(problem_encoder.classes_)} မျိုး")
print(f"   - ရောဂါ: {len([c for c in problem_encoder.classes_ if c in df[df['category']=='ရောဂါ']['problem_type'].unique()])} မျိုး")
print(f"   - ဖျက်ပိုး: {len([c for c in problem_encoder.classes_ if c in df[df['category']=='ဖျက်ပိုး']['problem_type'].unique()])} မျိုး")

print(f"\n✅ အားလုံးပြီးစီးပါပြီ!")
print(f"📁 မော်ဒယ်ဖိုင်များ: model/ folder တွင် သိမ်းဆည်းထားပါသည်။")
print(f"📊 ပုံများ: static/ folder တွင် သိမ်းဆည်းထားပါသည်။")
print(f"\nနောက်တစ်ဆင့်: py app.py")