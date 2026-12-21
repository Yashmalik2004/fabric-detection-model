
import os
import csv
import numpy as np
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Load trained model
model = load_model("fabric_detection_model.h5")

# Dataset configuration
test_dir = "./fabric-dataset/test"
img_size = 128
limit = 100

class_names = [
    "cotton-fabric",
    "denim-fabric",
    "silk-fabric",
    "nylon-fabric"
]

results = []
total_correct = 0
total_images = 0

print("\n========== FABRIC CLASSIFICATION TEST ==========\n")

for actual_class in class_names:

    folder = os.path.join(test_dir, actual_class)

    images = sorted([
        f for f in os.listdir(folder)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ])[:limit]

    correct = 0

    print(f"\n--- Actual Fabric: {actual_class} ---")

    for filename in images:

        img_path = os.path.join(folder, filename)

        img = image.load_img(
            img_path,
            target_size=(img_size, img_size)
        )

        img_array = image.img_to_array(img)
        img_array = np.expand_dims(img_array, axis=0) / 255.0

        prediction = model.predict(img_array, verbose=0)[0]

        predicted_class = class_names[np.argmax(prediction)]

        # Check prediction
        is_correct = predicted_class == actual_class

        if is_correct:
            correct += 1

        total_correct += int(is_correct)
        total_images += 1

        # Store only the predicted fabric name in the prediction column
        results.append([
            actual_class,
            filename,
            predicted_class,
            "Correct" if is_correct else "Incorrect"
        ])

        print(predicted_class)

    accuracy = (correct / len(images)) * 100 if images else 0

    print(f"Accuracy: {correct}/{len(images)} ({accuracy:.2f}%)")


# Overall accuracy
overall_accuracy = (
    total_correct / total_images * 100
    if total_images else 0
)

print("\n========== FINAL RESULTS ==========")
print(f"Total images tested: {total_images}")
print(f"Correct predictions: {total_correct}")
print(f"Incorrect predictions: {total_images - total_correct}")
print(f"Overall accuracy: {overall_accuracy:.2f}%")


# Save results to CSV
with open("fabric_test_results.csv", "w", newline="") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Actual Fabric",
        "Image Name",
        "Predicted Fabric",
        "Result"
    ])

    writer.writerows(results)

print("\nDetailed results saved to fabric_test_results.csv")
