from typing import List
import numpy as np
import pandas as pd

# ---------- RC4 IMPLEMENTATION (same as before) ----------

def rc4_init(key: List[int]):
    S = list(range(256))
    j = 0
    key_len = len(key)

    for i in range(256):
        j = (j + S[i] + key[i % key_len]) % 256
        S[i], S[j] = S[j], S[i]

    return S

def rc4_keystream(key: List[int], n_bytes: int):
    S = rc4_init(key)
    i = 0
    j = 0
    out = []

    for _ in range(n_bytes):
        i = (i + 1) % 256
        j = (j + S[i]) % 256
        S[i], S[j] = S[j], S[i]
        K = S[(S[i] + S[j]) % 256]
        out.append(K)

    return out

# ---------- STEP 3: GENERATE CSV WITH 2^17 SAMPLES ----------

def generate_rc4_dataset(num_samples=2**17, key_len=16, output_csv="rc4_data.csv"):
    print(f"Generating {num_samples} samples...")
    # Random keys: shape (num_samples, key_len)
    keys = np.random.randint(0, 256, size=(num_samples, key_len), dtype=np.int32)

    target_bytes = []

    # For each key, compute RC4 keystream and take 2nd byte
    for idx in range(num_samples):
        key = keys[idx].tolist()
        ks = rc4_keystream(key, 2)  # first 2 keystream bytes
        second_byte = ks[1]         # 2nd byte (index 1)
        target_bytes.append(second_byte)

        if (idx + 1) % 10000 == 0:
            print(f"Generated {idx+1}/{num_samples} samples")

    # Build DataFrame
    data = {}
    for i in range(key_len):
        data[f"k{i}"] = keys[:, i]
    data["target_byte"] = np.array(target_bytes, dtype=np.int32)

    df = pd.DataFrame(data)
    df.to_csv(output_csv, index=False)

    print("Saved dataset to:", output_csv)
    print("Preview:")
    print(df.head())

if __name__ == "__main__":
    generate_rc4_dataset()