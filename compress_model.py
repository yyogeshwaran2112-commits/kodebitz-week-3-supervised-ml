import joblib
import os

model_path = "models/best_regression_model.pkl"

model = joblib.load(model_path)

compressed_path = "models/best_regression_model_compressed.pkl"

joblib.dump(model, compressed_path, compress=3)

original_size = os.path.getsize(model_path) / (1024 * 1024)
compressed_size = os.path.getsize(compressed_path) / (1024 * 1024)

print("MODEL COMPRESSION RESULTS")
print("-------------------------")
print(f"Original Size: {original_size:.2f} MB")
print(f"Compressed Size: {compressed_size:.2f} MB")