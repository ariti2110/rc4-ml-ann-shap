from typing import List
import numpy as np

# ---------- RC4 IMPLEMENTATION (same as step 1) ----------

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

# ---------- STEP 2: GENERATE 10 SAMPLES ----------

def demo_samples(num_samples=10, key_len=16, n_keystream=8):
    for i in range(num_samples):
        # random key: 16 bytes, values 0–255
        key = np.random.randint(0, 256, size=key_len).tolist()
        ks = rc4_keystream(key, n_keystream)

        print(f"Sample {i+1}")
        print(" Key       :", " ".join(f"{b:02x}" for b in key))
        print(" Keystream :", " ".join(f"{b:02x}" for b in ks))
        print("-" * 50)

if __name__ == "__main__":
    demo_samples()