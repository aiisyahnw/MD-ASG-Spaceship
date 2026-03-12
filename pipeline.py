"""
ASG 04 – Main Pipeline
Orchestrates the entire machine learning workflow.
"""

from data_ingestion import ingest_data
from pre_processing import preprocess
from train import train
from evaluation import evaluate

def run_main_pipeline():
    print("Memulai Pipeline Spaceship Titanic")
    print("-" * 30)

    ingest_data()

    train_data, test_data = preprocess()

    run_id = train(train_data)

    accuracy, precision, recall = evaluate(test_data, run_id)
    
    print("-" * 30)
    print("Pipeline Berhasil Dijalankan!")
    print(f"Hasil Akhir Akurasi: {accuracy:.4f}")
    
    if accuracy > 0.70:
        print("Status: Model layak digunakan untuk aplikasi Streamlit.")
    else:
        print("Status: Akurasi agak rendah, pertimbangkan untuk menambah fitur.")

if __name__ == "__main__":
    run_main_pipeline()