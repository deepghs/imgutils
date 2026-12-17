"""
Pure-Python systematic BCH encoder used as a fallback when the optional C extension
``bchlib`` is unavailable (e.g. on Python versions without prebuilt ``bchlib`` wheels).
"""

from functools import lru_cache


@lru_cache()
def _build_generator_poly(t: int, prim_poly: int) -> int:
    m = prim_poly.bit_length() - 1
    n = (1 << m) - 1
    alpha_to = [0] * n
    index_of = [0] * (n + 1)
    x = 1
    for i in range(n):
        alpha_to[i] = x
        index_of[x] = i
        x <<= 1
        if x & (1 << m):
            x ^= prim_poly

    def _mul_gf2(a: int, b: int) -> int:
        result = 0
        while b:
            if b & 1:
                result ^= a
            a <<= 1
            b >>= 1
        return result

    def _mul_gf2m(p, q):
        out = [0] * (len(p) + len(q) - 1)
        for i, a in enumerate(p):
            if not a:
                continue
            ia = index_of[a]
            for j, b in enumerate(q):
                if b:
                    out[i + j] ^= alpha_to[(ia + index_of[b]) % n]
        return out

    gen = 1
    seen = set()
    for root in range(1, 2 * t + 1):
        if root in seen:
            continue
        coset = []
        c = root
        while c not in seen:
            seen.add(c)
            coset.append(c)
            c = (c * 2) % n
        factor = [1]
        for c in coset:
            factor = _mul_gf2m(factor, [alpha_to[c], 1])
        min_poly = 0
        for i, v in enumerate(factor):
            if v:
                min_poly |= (1 << i)
        gen = _mul_gf2(gen, min_poly)
    return gen


@lru_cache()
def _build_encode_table(t: int, prim_poly: int):
    gen = _build_generator_poly(t, prim_poly)
    ecc_bits = gen.bit_length() - 1
    mask = (1 << ecc_bits) - 1
    top_bit = 1 << (ecc_bits - 1)
    table = []
    for byte in range(256):
        rem = byte << (ecc_bits - 8)
        for _ in range(8):
            if rem & top_bit:
                rem = ((rem << 1) & mask) ^ (gen & mask)
            else:
                rem = (rem << 1) & mask
        table.append(rem)
    return gen, ecc_bits, mask, tuple(table)


def bch_encode(data, t: int = 16, prim_poly: int = 17475) -> bytearray:
    """
    Compute the systematic BCH parity bytes matching ``bchlib.BCH(t, prim_poly).encode(data)``.

    :param data: Input message bytes.
    :param t: Error correction capability in bits.
    :param prim_poly: Primitive polynomial of the underlying Galois field.
    :return: Parity bytes.
    """
    _, ecc_bits, mask, table = _build_encode_table(t, prim_poly)
    rem = 0
    for byte in data:
        feedback = ((rem >> (ecc_bits - 8)) & 0xFF) ^ byte
        rem = ((rem << 8) & mask) ^ table[feedback]
    ecc_bytes = (ecc_bits + 7) // 8
    rem <<= (ecc_bytes * 8 - ecc_bits)
    return bytearray(rem.to_bytes(ecc_bytes, byteorder='big'))
