import pandas as pd
import numpy as np
import time
import sys
import glob
import os

import matplotlib.pyplot as plt
import seaborn as sns


from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score, confusion_matrix
import xgboost as xgb
import lightgbm as lgb

import warnings
warnings.filterwarnings('ignore')


DATASET_DIR = '.' 
POSSIBLE_LBL_COLS = ['Label', 'label', 'Class']

MAX_SAMPLES_PER_FILE = 50000  

def find_column(df, possible_names):
    col_names = [str(c) for c in df.columns]
    for name in possible_names:
        if name in col_names: return name
    for name in possible_names:
        clean_name = name.replace('_', '').replace(' ', '').lower()
        for col in col_names:
            clean_col = col.replace('_', '').replace(' ', '').lower()
            if clean_name == clean_col: return col
    return None

def is_attack(label_val):
    val = str(label_val).strip().upper()
    if val in ['BENIGN', 'NORMAL', '0', 'NAN', '']: return 0
    return 1


class MLComparativeEngine:
    def __init__(self):
        self.models = {
            "XGBoost": xgb.XGBClassifier(n_estimators=100, learning_rate=0.1, eval_metric='logloss', random_state=42, n_jobs=-1),
            "LightGBM": lgb.LGBMClassifier(n_estimators=100, learning_rate=0.1, random_state=42, verbose=-1, n_jobs=-1)
        }
        self.results = []

    def run_evaluation(self, X_train, X_test, y_train, y_test):
        print("\n" + "="*95)
        print(" INITIALIZING DIRECT FLOW ML ENGINE ".center(95, "="))
        print("="*95)
        print(f"[INFO] Training Data Size: {len(X_train):,} samples")
        print(f"[INFO] Testing Data Size:  {len(X_test):,} samples\n")
        
        for name, model in self.models.items():
            print(f"[*] Training model: {name.upper()}")
            try:
                start_train = time.time()
                sys.stdout.write("    Fitting parameters... ")
                sys.stdout.flush()
                model.fit(X_train, y_train)
                print("Done.")
                train_time = time.time() - start_train
                
                sys.stdout.write("    Generating predictions... ")
                sys.stdout.flush()
                start_pred = time.time()
                predictions = model.predict(X_test)
                pred_time = time.time() - start_pred
                print("Done.")
                
                acc = accuracy_score(y_test, predictions)
                f1 = f1_score(y_test, predictions, zero_division=0)
                precision = precision_score(y_test, predictions, zero_division=0)
                recall = recall_score(y_test, predictions, zero_division=0)
                
                print(f"    [+] Acc: {acc:.4f} | Prec: {precision:.4f} | Rec: {recall:.4f} | F1: {f1:.4f} | Time: {train_time+pred_time:.2f}s\n")
                
                self.results.append({
                    "Model": name,
                    "Accuracy": acc,
                    "Precision": precision,
                    "Recall": recall,
                    "F1-Score": f1,
                    "Total Time (s)": round(train_time + pred_time, 4),
                    "Matrix": confusion_matrix(y_test, predictions)
                })
                
            except Exception as e:
                print(f"\n    [!] {name} failed: {e}. Skipping.")
                continue
            
        self._print_results()

    def _print_results(self):
        results_df = pd.DataFrame(self.results).sort_values(by="F1-Score", ascending=False).reset_index(drop=True)
        
        print("\n" + "="*95)
        print(" FINAL ARCHITECTURE EVALUATION RANKINGS ".center(95, "="))
        print("="*95)
        header = f"{'Rank':<5} | {'Model Architecture':<20} | {'Accuracy':<10} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10} | {'Speed (s)':<10}"
        print(header)
        print("-" * 95)
        
        for idx, row in results_df.iterrows():
            line = f"{idx+1:<5} | {row['Model']:<20} | {row['Accuracy']:<10.4f} | {row['Precision']:<10.4f} | {row['Recall']:<10.4f} | {row['F1-Score']:<10.4f} | {row['Total Time (s)']:<10.4f}"
            print(line)
        print("="*95 + "\n")

    def generate_visuals(self):
        if not self.results:
            return
            
        print("[*] Generating Performance Visualizations...")
        results_df = pd.DataFrame(self.results)
        
        sns.set_theme(style="whitegrid")
        
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        fig.suptitle('DDoS Detection: Performance vs. Latency', fontsize=14, fontweight='bold')
        custom_palette = ['#4C72B0', '#002060']

        sns.barplot(ax=axes[0], x='Model', y='F1-Score', data=results_df, palette=custom_palette)
        axes[0].set_title('F1-Score', fontsize=12)
        axes[0].set_ylim(0.95, 1.0) # Adjusted zoom to highlight tiny differences
        for p in axes[0].patches:
            axes[0].annotate(f'{p.get_height():.4f}', (p.get_x() + p.get_width() / 2., p.get_height()), 
                             ha='center', va='bottom', fontsize=10, fontweight='bold')

        sns.barplot(ax=axes[1], x='Model', y='Total Time (s)', data=results_df, palette=custom_palette)
        axes[1].set_title('Training Latency', fontsize=12)
        axes[1].set_ylabel('Seconds')
        for p in axes[1].patches:
            axes[1].annotate(f'{p.get_height():.2f}s', (p.get_x() + p.get_width() / 2., p.get_height()), 
                             ha='center', va='bottom', fontsize=10, fontweight='bold')

        plt.tight_layout()
        plt.savefig('Model_Comparison_Small_Blue.png', dpi=300) 
        
        fig2, axes2 = plt.subplots(1, 2, figsize=(10, 4))
        fig2.suptitle('Confusion Matrix Analysis', fontsize=14, fontweight='bold')
        
        for i, row in enumerate(self.results):
            sns.heatmap(row['Matrix'], annot=True, fmt='d', cmap='Blues', ax=axes2[i], cbar=False,
                        annot_kws={"size": 12, "weight": "bold"})
            axes2[i].set_title(f"{row['Model']}", fontsize=12)
            axes2[i].set_xlabel('Predicted Label (0=Normal, 1=Attack)', fontsize=10)
            axes2[i].set_ylabel('True Label', fontsize=10)

        plt.tight_layout()
        plt.savefig('Confusion_Matrices_Blue.png', dpi=300)
        plt.show()


def run_pipeline():
    print("\n" + "*"*85)
    print(" PRE-PROCESSED FLOW DDoS DETECTION PIPELINE (PARQUET EDITION) ".center(85))
    print("*"*85 + "\n")
    
    parquet_files = glob.glob(os.path.join(DATASET_DIR, '*.parquet'))
    
    if not parquet_files:
        print(f"[!] No .parquet files found in directory: {DATASET_DIR}")
        return
    
    print(f"[*] Found {len(parquet_files)} Parquet files. Assembling Flow Dataset...\n")
    
    df_list = []
    
    for file_path in parquet_files:
        filename = os.path.basename(file_path)
        sys.stdout.write(f"    Loading {filename}... ")
        sys.stdout.flush()
        
        try:
            df = pd.read_parquet(file_path)
            
            lbl_col = find_column(df, POSSIBLE_LBL_COLS)
            if not lbl_col:
                print("Missing Label column. Skipped.")
                continue
                
         
            df.rename(columns={lbl_col: 'Target_Label'}, inplace=True)
            
            
            if len(df) > MAX_SAMPLES_PER_FILE:
                df = df.sample(n=MAX_SAMPLES_PER_FILE, random_state=42)
                
            df_list.append(df)
            print(f"Loaded {len(df):,} rows.")
            
        except Exception as e:
            print(f"Error: {e}")
            continue

    if not df_list:
        print("\n[!] Failed to load any valid data.")
        return

    print("\n[*] Concatenating data and performing Data Cleansing...")
    full_df = pd.concat(df_list, ignore_index=True)
    
 
    y = full_df['Target_Label'].apply(is_attack)
    X = full_df.drop('Target_Label', axis=1)
    
  
    X = X.select_dtypes(include=[np.number])
    
 
    X.replace([np.inf, -np.inf], np.nan, inplace=True)
    X.fillna(0, inplace=True)
    
    attack_count = y.sum()
    normal_count = len(y) - attack_count
    
    print(f"    [+] Total Flow Records: {len(full_df):,}")
    print(f"    [+] Class Distribution -> Normal: {normal_count:,} | Attacks: {attack_count:,}")

    if attack_count < 2:
        print("\n[!] CRITICAL: Not enough attacks to train ML models.")
        return

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y if attack_count > 5 else None
    )
    
    engine = MLComparativeEngine()
    engine.run_evaluation(X_train, X_test, y_train, y_test)
    
   
    engine.generate_visuals()
    
    print("[*] Capstone Execution Terminated Successfully.")

if __name__ == "__main__":
    run_pipeline()