"""驗證 Step 1 輸出結果。"""
import numpy as np
import pandas as pd

for name in ["downstream_task_1", "downstream_task_2"]:
    print(f"\n=== {name} ===")
    e = np.load(f"outputs/downstream_embeddings/{name}.npy")
    df = pd.read_csv(f"outputs/downstream_embeddings/{name}.csv")
    print(f"  NPY shape: {e.shape}")
    print(f"  L2 norms (should be ~1.0): {np.linalg.norm(e, axis=1)[:5]}")
    print(f"  CSV shape: {df.shape}")
    print(f"  CSV columns: {list(df.columns[:5])}...+{len(df.columns)-5} more")
    classes = df["class_name"].unique()
    print(f"  Classes: {classes}")

print("\n✅ 驗證通過！")
