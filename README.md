# RC4 Keystream Analysis with ANN and SHAP

This project investigates whether the **second keystream byte of the RC4 stream cipher** can be predicted from the secret key using machine learning and explainable AI.

## Project Context

This project was carried out by me during my industrial training at **Scientific Analysis Group (SAG), DRDO, Ministry of Defence, Delhi**, as part of my B.Tech (CSE) program. The work was completed during the training period from **08 December 2025 to 06 May 2026** on the topic **“Cryptanalysis of RC4 Cipher.”**

In this project:

- RC4 was implemented and verified using official test vectors from RFC 6229.
- A dataset of random keys and corresponding second keystream bytes was generated.
- An Artificial Neural Network (ANN) was trained to predict the second keystream byte from key bytes.
- SHAP was used to analyze feature importance of key bytes.

---

## Project Structure

- `rc4_step1.py` – RC4 implementation and verification with RFC 6229 test vector.
- `rc4_step2_samples.py` – Prints example random key to keystream pairs.
- `rc4_step3_make_csv.py` – Generates `rc4_data.csv` with \(2^{17} = 131072\) samples.
- `rc4_step4_train_ann.py` – Loads CSV, trains ANN classifier, and prints test accuracy.
- `rc4_step5_shap.py` – Computes approximate global SHAP importance scores per key byte.
- `.gitignore` – Ignores virtual environment, cache files, and generated CSV data.

`rc4_data.csv` is not tracked in Git because it is large and can be regenerated using the dataset generation script.

---

## RC4 Implementation

The RC4 implementation follows the standard structure:

- **Key Scheduling Algorithm (KSA)** to initialize and permute the 256-byte state array `S`.
- **Pseudo-Random Generation Algorithm (PRGA)** to generate keystream bytes.

Correctness was verified using the RFC 6229 test vector for key `01 02 03 04 05`, where the first 16 keystream bytes are:

`b2 39 63 05 f0 3d c0 27 cc c3 52 4a 0a 11 18 a8`

This confirms that the RC4 implementation is working correctly.

---

## Dataset Generation

`rc4_step3_make_csv.py` creates a supervised learning dataset with:

- **Features:** 16 key bytes `k0` to `k15`
- **Label:** second keystream byte `target_byte`
- **Samples:** \(2^{17} = 131072\)

For each sample:

1. A random 16-byte key is generated.
2. RC4 is run to obtain keystream bytes.
3. The second keystream byte is stored as the target class.
4. The key bytes and target byte are written to the CSV file.

---

## Neural Network Model

`rc4_step4_train_ann.py` trains a feed-forward neural network using TensorFlow/Keras.

### Model architecture

- Input layer: 16 features
- Dense layer: 128 neurons, ReLU activation
- Dense layer: 64 neurons, ReLU activation
- Output layer: 256 neurons, softmax activation

### Training setup

- 80% training data, 20% test data
- StandardScaler for feature normalization
- One-hot encoding for the target labels
- Categorical cross-entropy loss
- Adam optimizer

### Observation

The model achieves accuracy close to random guessing for 256 classes. This suggests that the second RC4 keystream byte behaves like **pseudorandom noise** with respect to the key in this experimental setting.

---

## SHAP Explainability

`rc4_step5_shap.py` uses SHAP to estimate the contribution of each key byte to the model’s predictions.

### SHAP workflow

- A small background subset of training data is selected.
- A subset of test samples is explained.
- SHAP values are computed using KernelExplainer.
- Global importance is estimated by averaging absolute SHAP values across samples and classes.

### Observation

The SHAP importance values for `k0` to `k15` are generally very small and similar. No single key byte shows a dominant effect on prediction, which aligns with the low ANN accuracy.

---

## How to Run

Install dependencies:

```bash
pip install numpy pandas scikit-learn tensorflow shap matplotlib
```

Run the scripts in order:

```bash
python rc4_step1.py
python rc4_step2_samples.py
python rc4_step3_make_csv.py
python rc4_step4_train_ann.py
python rc4_step5_shap.py
```

---

## Conclusion

This project studies the predictability of the second RC4 keystream byte using machine learning. After implementing and validating RC4, generating a large dataset, training an ANN, and applying SHAP, the results indicate that the model cannot learn a strong predictive relationship between the key bytes and the second keystream byte. In this setup, the output behaves effectively like pseudorandom data from the model’s perspective.

---

## Skills and Tools Used

- Python
- NumPy
- Pandas
- Scikit-learn
- TensorFlow / Keras
- SHAP
- VS Code
- Git and GitHub

---

## Author

**Ariti Chawla**  
B.Tech (CSE)  
Project completed during industrial training at **SAG, DRDO**
