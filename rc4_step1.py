from typing import List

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

def check_rc4_test_vector():
    key_hex = "01 02 03 04 05".split()
    key = [int(b, 16) for b in key_hex]

    expected_hex = "b2 39 63 05 f0 3d c0 27 cc c3 52 4a 0a 11 18 a8".split()
    expected = [int(b, 16) for b in expected_hex]

    ks = rc4_keystream(key, 16)

    print("Generated :", [f"{b:02x}" for b in ks])
    print("Expected  :", [f"{b:02x}" for b in expected])

    if ks == expected:
        print("RC4 implementation matches test vector")
    else:
        print("RC4 implementation is wrong")

check_rc4_test_vector()