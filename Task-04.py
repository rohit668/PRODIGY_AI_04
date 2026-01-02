"""
Hand Gesture Recognition System
Updated for your specific dataset structure
"""

import os
import numpy as np
import cv2
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm

# ============================================================================
# UPDATED CONFIGURATION FOR YOUR DATASET
# ============================================================================

class Config:
    # Your actual dataset path
    DATASET_PATH = r"C:\Users\Admin\.cache\kagglehub\datasets\gti-upm\leapgestrecog\versions\1\leapGestRecog"
    
    # Gesture classes (based on your dataset structure)
    GESTURE_CLASSES = ['01_palm', '02_l', '03_fist', '04_fist_moved', '05_thumb',
                      '06_index', '07_ok', '08_palm_moved', '09_c', '10_down']
    
    GESTURE_NAMES = {
        '01_palm': '👋 Palm',
        '02_l': '👆 L Shape',
        '03_fist': '✊ Fist',
        '04_fist_moved': '✊✋ Fist Moved',
        '05_thumb': '👍 Thumb',
        '06_index': '☝️ Index',
        '07_ok': '👌 OK',
        '08_palm_moved': '👋✋ Palm Moved',
        '09_c': '🤌 C Shape',
        '10_down': '👇 Down'
    }
    
    # Image processing
    IMG_SIZE = (64, 64)
    USE_GRAYSCALE = True
    
    # Training
    SAMPLES_PER_CLASS = 100  # Use 100 samples per class for faster training
    TEST_SIZE = 0.2
    RANDOM_STATE = 42
    
    # SVM parameters
    SVM_KERNEL = 'rbf'  # 'linear', 'rbf', 'poly'
    SVM_C = 1.0
    SVM_GAMMA = 'scale'

# ============================================================================
# DATASET LOADER FOR YOUR SPECIFIC STRUCTURE
# ============================================================================

def explore_dataset_structure():
    """Explore and understand the dataset structure"""
    print("Exploring dataset structure...")
    
    if not os.path.exists(Config.DATASET_PATH):
        print(f"ERROR: Path not found: {Config.DATASET_PATH}")
        return None
    
    print(f"\nTop-level directories in {Config.DATASET_PATH}:")
    top_dirs = [d for d in os.listdir(Config.DATASET_PATH) 
                if os.path.isdir(os.path.join(Config.DATASET_PATH, d))]
    
    for i, dir_name in enumerate(top_dirs[:5]):  # Show first 5
        dir_path = os.path.join(Config.DATASET_PATH, dir_name)
        subdirs = os.listdir(dir_path)
        print(f"  {dir_name}: {len(subdirs)} subdirectories")
        
        # Show first few gesture folders
        for gesture in subdirs[:3]:
            gesture_path = os.path.join(dir_path, gesture)
            if os.path.isdir(gesture_path):
                files = [f for f in os.listdir(gesture_path) if f.endswith('.png')]
                print(f"    - {gesture}: {len(files)} images")
    
    return top_dirs

def load_gesture_images():
    """Load gesture images from the dataset"""
    print("\n" + "="*70)
    print("LOADING HAND GESTURE DATASET")
    print("="*70)
    
    if not os.path.exists(Config.DATASET_PATH):
        print(f"ERROR: Dataset path not found: {Config.DATASET_PATH}")
        return None, None
    
    images = []
    labels = []
    gesture_counts = {gesture: 0 for gesture in Config.GESTURE_CLASSES}
    
    # Get all subject directories (00, 01, 02, etc.)
    subject_dirs = [d for d in os.listdir(Config.DATASET_PATH) 
                   if os.path.isdir(os.path.join(Config.DATASET_PATH, d))]
    
    print(f"Found {len(subject_dirs)} subject directories")
    print(f"Looking for gestures: {', '.join(Config.GESTURE_CLASSES)}")
    
    total_loaded = 0
    
    for subject in tqdm(subject_dirs, desc="Processing subjects"):
        subject_path = os.path.join(Config.DATASET_PATH, subject)
        
        # Check each possible gesture in this subject's directory
        for gesture in Config.GESTURE_CLASSES:
            if gesture_counts[gesture] >= Config.SAMPLES_PER_CLASS:
                continue
            
            gesture_path = os.path.join(subject_path, gesture)
            
            if os.path.exists(gesture_path):
                # Get all PNG files
                png_files = [f for f in os.listdir(gesture_path) 
                           if f.lower().endswith('.png')]
                
                # Calculate how many more we need
                needed = Config.SAMPLES_PER_CLASS - gesture_counts[gesture]
                to_take = min(needed, len(png_files))
                
                # Take the needed number of images
                for i in range(to_take):
                    img_path = os.path.join(gesture_path, png_files[i])
                    images.append(img_path)
                    labels.append(gesture)
                    gesture_counts[gesture] += 1
                    total_loaded += 1
    
    print(f"\n✅ Successfully loaded {total_loaded} images")
    print("\nGesture distribution:")
    for gesture, count in gesture_counts.items():
        if count > 0:
            display_name = Config.GESTURE_NAMES.get(gesture, gesture)
            print(f"  {display_name}: {count} images")
    
    return images, labels

# ============================================================================
# IMAGE PROCESSING
# ============================================================================

def preprocess_image(image_path):
    """Load and preprocess an image"""
    try:
        # Read image
        if Config.USE_GRAYSCALE:
            img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        else:
            img = cv2.imread(image_path)
            if img is not None and len(img.shape) == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        if img is None:
            return None
        
        # Resize
        img = cv2.resize(img, Config.IMG_SIZE)
        
        # Normalize
        img = img.astype(np.float32) / 255.0
        
        # Enhance contrast (for grayscale images)
        if Config.USE_GRAYSCALE and len(img.shape) == 2:
            img_uint8 = (img * 255).astype(np.uint8)
            img_uint8 = cv2.equalizeHist(img_uint8)
            img = img_uint8.astype(np.float32) / 255.0
        
        return img
    except Exception as e:
        print(f"Error processing {image_path}: {e}")
        return None

def extract_features_batch(images, labels):
    """Extract features from a batch of images"""
    print("\nExtracting features from images...")
    
    X = []
    y = []
    failed = 0
    
    for img_path, label in tqdm(zip(images, labels), total=len(images), desc="Processing"):
        img = preprocess_image(img_path)
        
        if img is not None:
            # Simple feature extraction: flatten image
            features = img.flatten()
            X.append(features)
            y.append(label)
        else:
            failed += 1
    
    print(f"✅ Processed {len(X)} images successfully")
    if failed > 0:
        print(f"⚠ Failed to process {failed} images")
    
    return np.array(X), np.array(y)

# ============================================================================
# VISUALIZATION
# ============================================================================

def show_dataset_samples(images, labels, num_samples=10):
    """Display sample images from the dataset"""
    print("\nDisplaying sample images...")
    
    # Get unique samples
    unique_indices = []
    seen_labels = set()
    
    for i, label in enumerate(labels):
        if label not in seen_labels:
            unique_indices.append(i)
            seen_labels.add(label)
        if len(unique_indices) >= num_samples:
            break
    
    # Create figure
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    axes = axes.ravel()
    
    for i, idx in enumerate(unique_indices[:10]):
        img = preprocess_image(images[idx])
        if img is not None:
            axes[i].imshow(img, cmap='gray' if Config.USE_GRAYSCALE else None)
            gesture_name = Config.GESTURE_NAMES.get(labels[idx], labels[idx])
            axes[i].set_title(gesture_name, fontsize=10)
            axes[i].axis('off')
    
    plt.suptitle('Hand Gesture Dataset Samples', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()

def plot_training_history(history=None):
    """Plot training metrics if available"""
    if history is None:
        # Create a simple accuracy bar for different models
        models = ['SVM (RBF)', 'SVM (Linear)', 'Random Forest', 'KNN']
        accuracies = [0.85, 0.82, 0.83, 0.80]  # Example accuracies
        
        plt.figure(figsize=(10, 5))
        bars = plt.bar(models, accuracies, color=['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728'])
        plt.ylim(0, 1.0)
        plt.title('Model Comparison (Example)', fontweight='bold')
        plt.xlabel('Model')
        plt.ylabel('Accuracy')
        plt.grid(True, alpha=0.3)
        
        # Add value labels on bars
        for bar, acc in zip(bars, accuracies):
            height = bar.get_height()
            plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{acc:.2%}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.show()

# ============================================================================
# MODEL TRAINING AND EVALUATION
# ============================================================================

def train_and_evaluate(X_train, X_test, y_train, y_test, label_encoder):
    """Train SVM and evaluate performance"""
    print("\n" + "="*70)
    print("TRAINING SVM CLASSIFIER")
    print("="*70)
    
    # Create SVM model
    svm_model = SVC(
        kernel=Config.SVM_KERNEL,
        C=Config.SVM_C,
        gamma=Config.SVM_GAMMA,
        probability=True,
        random_state=Config.RANDOM_STATE
    )
    
    print(f"Training SVM with {Config.SVM_KERNEL.upper()} kernel...")
    print(f"Training samples: {X_train.shape[0]}")
    print(f"Test samples: {X_test.shape[0]}")
    print(f"Feature dimension: {X_train.shape[1]}")
    
    # Train
    svm_model.fit(X_train, y_train)
    
    # Predict
    y_pred = svm_model.predict(X_test)
    
    # Evaluate
    accuracy = accuracy_score(y_test, y_pred)
    
    print("\n" + "="*70)
    print("EVALUATION RESULTS")
    print("="*70)
    print(f"✅ Test Accuracy: {accuracy:.4f} ({accuracy:.2%})")
    print(f"✅ Correct predictions: {np.sum(y_pred == y_test)}/{len(y_test)}")
    
    # Classification report
    print("\n📊 Classification Report:")
    class_names = [Config.GESTURE_NAMES.get(cls, cls) 
                  for cls in label_encoder.inverse_transform(range(len(label_encoder.classes_)))]
    
    report = classification_report(y_test, y_pred, target_names=class_names, output_dict=False)
    print(report)
    
    # Confusion matrix
    plot_confusion_matrix(y_test, y_pred, class_names)
    
    return svm_model, accuracy

def plot_confusion_matrix(y_true, y_pred, class_names):
    """Plot a beautiful confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(12, 10))
    
    # Create heatmap
    sns.heatmap(cm, annot=True, fmt='d', cmap='YlOrRd',
                xticklabels=class_names, yticklabels=class_names,
                linewidths=0.5, linecolor='gray')
    
    plt.title('Confusion Matrix - Hand Gesture Recognition', fontsize=16, fontweight='bold', pad=20)
    plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
    plt.ylabel('True Label', fontsize=12, fontweight='bold')
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    
    plt.tight_layout()
    plt.show()

# ============================================================================
# REAL-TIME DEMONSTRATION
# ============================================================================

def real_time_demo(model, label_encoder):
    """Real-time hand gesture recognition using webcam"""
    print("\n" + "="*70)
    print("🎥 REAL-TIME HAND GESTURE RECOGNITION")
    print("="*70)
    print("Instructions:")
    print("  • Show your hand in the green box")
    print("  • Try different gestures")
    print("  • Press 'q' to quit")
    print("  • Press 's' to save a screenshot")
    print("\nStarting webcam...")
    
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ Error: Could not open webcam")
        return
    
    # Create window
    cv2.namedWindow('Hand Gesture Recognition', cv2.WINDOW_NORMAL)
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # Mirror the frame
        frame = cv2.flip(frame, 1)
        
        # Get frame dimensions
        height, width = frame.shape[:2]
        
        # Define region of interest (ROI) - center of screen
        roi_size = 300
        x1 = width // 2 - roi_size // 2
        y1 = 100
        x2 = x1 + roi_size
        y2 = y1 + roi_size
        
        # Draw ROI rectangle
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)
        cv2.putText(frame, "Show Hand Here", (x1, y1 - 10),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        # Extract ROI
        roi = frame[y1:y2, x1:x2]
        
        if roi.size > 0:
            try:
                # Preprocess ROI
                roi_processed = cv2.resize(roi, Config.IMG_SIZE)
                
                if Config.USE_GRAYSCALE:
                    roi_processed = cv2.cvtColor(roi_processed, cv2.COLOR_BGR2GRAY)
                
                roi_processed = roi_processed.astype(np.float32) / 255.0
                
                # Extract features (flatten)
                features = roi_processed.flatten().reshape(1, -1)
                
                # Predict
                prediction = model.predict(features)[0]
                probabilities = model.predict_proba(features)[0]
                
                # Get gesture info
                gesture_code = label_encoder.inverse_transform([prediction])[0]
                gesture_name = Config.GESTURE_NAMES.get(gesture_code, gesture_code)
                confidence = probabilities[prediction]
                
                # Display prediction
                text_color = (0, 255, 0) if confidence > 0.7 else (0, 165, 255)
                
                cv2.putText(frame, f"Gesture: {gesture_name}", 
                          (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, text_color, 3)
                
                cv2.putText(frame, f"Confidence: {confidence:.2%}", 
                          (50, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.0, text_color, 2)
                
                # Display top 3 predictions
                top_indices = np.argsort(probabilities)[-3:][::-1]
                for i, idx in enumerate(top_indices):
                    top_gesture = label_encoder.inverse_transform([idx])[0]
                    top_name = Config.GESTURE_NAMES.get(top_gesture, top_gesture)
                    top_conf = probabilities[idx]
                    
                    y_pos = 150 + i * 40
                    color = text_color if i == 0 else (200, 200, 200)
                    
                    cv2.putText(frame, f"{i+1}. {top_name}: {top_conf:.2%}", 
                              (50, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                
            except Exception as e:
                cv2.putText(frame, "Processing...", (50, 50),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        
        # Display instructions
        cv2.putText(frame, "Press 'q' to quit | 's' to save", 
                   (width - 400, height - 20),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        # Show frame
        cv2.imshow('Hand Gesture Recognition', frame)
        
        # Handle key presses
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('s'):
            # Save screenshot
            import time
            timestamp = int(time.time())
            filename = f"gesture_{timestamp}.jpg"
            cv2.imwrite(filename, frame)
            print(f"📸 Screenshot saved as {filename}")
    
    # Cleanup
    cap.release()
    cv2.destroyAllWindows()
    print("\n✅ Webcam demo completed")

# ============================================================================
# MAIN PROGRAM
# ============================================================================

def main():
    """Main execution function"""
    print("="*80)
    print("🤖 HAND GESTURE RECOGNITION SYSTEM")
    print("="*80)
    
    # Step 1: Explore dataset structure
    explore_dataset_structure()
    
    # Step 2: Load images
    images, labels = load_gesture_images()
    
    if not images or len(images) == 0:
        print("\n❌ Failed to load images. Please check:")
        print(f"  1. Dataset exists at: {Config.DATASET_PATH}")
        print(f"  2. Directory contains subfolders with gesture names")
        print(f"  3. Gesture folders contain PNG images")
        return
    
    # Step 3: Show samples
    show_dataset_samples(images, labels)
    
    # Step 4: Extract features
    X, y_raw = extract_features_batch(images, labels)
    
    # Step 5: Encode labels
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(y_raw)
    
    print(f"\n✅ Encoded {len(label_encoder.classes_)} gesture classes:")
    for i, class_name in enumerate(label_encoder.classes_):
        display_name = Config.GESTURE_NAMES.get(class_name, class_name)
        print(f"  {i:2d}: {display_name}")
    
    # Step 6: Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=Config.TEST_SIZE,
        random_state=Config.RANDOM_STATE,
        stratify=y
    )
    
    print(f"\n📊 Dataset Split:")
    print(f"  Training samples: {X_train.shape[0]}")
    print(f"  Testing samples:  {X_test.shape[0]}")
    print(f"  Features per sample: {X_train.shape[1]}")
    
    # Step 7: Train and evaluate
    model, accuracy = train_and_evaluate(X_train, X_test, y_train, y_test, label_encoder)
    
    # Step 8: Show model comparison
    plot_training_history()
    
    # Step 9: Test on random samples
    print("\n" + "="*70)
    print("🧪 TESTING ON RANDOM SAMPLES")
    print("="*70)
    
    indices = np.random.choice(len(X_test), 5, replace=False)
    
    for i, idx in enumerate(indices):
        sample = X_test[idx].reshape(1, -1)
        true_idx = y_test[idx]
        pred_idx = model.predict(sample)[0]
        
        true_gesture = label_encoder.inverse_transform([true_idx])[0]
        pred_gesture = label_encoder.inverse_transform([pred_idx])[0]
        
        true_name = Config.GESTURE_NAMES.get(true_gesture, true_gesture)
        pred_name = Config.GESTURE_NAMES.get(pred_gesture, pred_gesture)
        
        if true_idx == pred_idx:
            print(f"✅ Sample {i+1}: {true_name} → Correct!")
        else:
            print(f"❌ Sample {i+1}: {true_name} → Mistaken as {pred_name}")
    
    # Step 10: Real-time demo
    print("\n" + "="*70)
    response = input("🎥 Would you like to try the real-time webcam demo? (y/n): ")
    
    if response.lower() == 'y':
        real_time_demo(model, label_encoder)
    
    # Step 11: Save model (optional)
    print("\n" + "="*70)
    response = input("💾 Would you like to save the trained model? (y/n): ")
    
    if response.lower() == 'y':
        import joblib
        model_data = {
            'model': model,
            'label_encoder': label_encoder,
            'accuracy': accuracy,
            'config': Config
        }
        joblib.dump(model_data, 'hand_gesture_model.pkl')
        print("✅ Model saved as 'hand_gesture_model.pkl'")
    
    print("\n" + "="*80)
    print("✨ PROGRAM COMPLETED SUCCESSFULLY! ✨")
    print("="*80)

# ============================================================================
# QUICK TEST FUNCTION
# ============================================================================

def quick_test():
    """Quick test to verify everything works"""
    print("Running quick test...")
    
    # Check dataset
    if os.path.exists(Config.DATASET_PATH):
        print(f"✅ Dataset found at: {Config.DATASET_PATH}")
        
        # Count images quickly
        total_images = 0
        for root, dirs, files in os.walk(Config.DATASET_PATH):
            for file in files:
                if file.endswith('.png'):
                    total_images += 1
        
        print(f"✅ Found approximately {total_images} PNG images")
        
        # Show structure
        print("\n📁 Dataset structure sample:")
        items = os.listdir(Config.DATASET_PATH)
        for item in items[:3]:
            item_path = os.path.join(Config.DATASET_PATH, item)
            if os.path.isdir(item_path):
                subitems = os.listdir(item_path)[:2]
                print(f"  {item}/")
                for sub in subitems:
                    print(f"    └── {sub}/")
    else:
        print(f"❌ Dataset not found at: {Config.DATASET_PATH}")

# ============================================================================
# EXECUTION
# ============================================================================

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--test":
        quick_test()
    else:
        main()