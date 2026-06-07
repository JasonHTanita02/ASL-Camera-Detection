import csv
import os
 
CSV_PATH = "data/ASL_data.csv"

def init_csv():
    if not os.path.exists(CSV_PATH):
        with open(CSV_PATH, mode='w', newline='') as file:
            writer = csv.writer(file)
            header = ["Label"]
            for i in range(21):  # 21 landmarks
                header.extend([f"x{i}", f"y{i}", f"z{i}"])
            writer.writerow(header)

def save_training_data(label, data):
    if data is None:
        print("No hand detected, skipping save.")
        return
    
    with open(CSV_PATH, mode='a', newline='') as file:
        writer = csv.writer(file)
        row = [label] + data
        writer.writerow(row)