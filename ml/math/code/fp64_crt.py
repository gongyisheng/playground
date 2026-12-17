"""FP64 -> scaled integers -> INT8 matmul -> CRT -> FP64.

Run: python3 fp64_crt.py (requires NumPy and PyTorch).
Edit the matrices and options in main() to explore the four stages.
CPU INT8 products use the private torch._int_mm API with INT32 accumulation.
Host-side scaling and reconstruction make this a teaching demo, not a benchmark.
"""

from fractions import Fraction
import math

import numpy as np
import torch


def encode_rows(matrix, exact=False):
    """Scale each row by a power of two, keeping 53 bits relative to its maximum.

    Fraction keeps scaling exact even for very large or very small exponents.
    int(Fraction) truncates toward zero. With exact=True, increase the scale
    until every scaled input is an integer, preserving all original FP64 bits.
    """
    integers = np.empty(matrix.shape, dtype=object)
    shifts, lost = [], 0
    for i, row in enumerate(matrix):
        largest = float(np.max(np.abs(row)))
        shift = 53 - math.frexp(largest)[1] if largest else 0
        scaled = [Fraction(float(x)) * Fraction(2)**shift for x in row]
        if exact:
            extra = max(x.denominator.bit_length() - 1 for x in scaled)
            shift += extra
            scaled = [x * (1 << extra) for x in scaled]
        integers[i] = [int(x) for x in scaled]
        lost += sum(x != int(x) for x in scaled)
        shifts.append(shift)
    return integers, shifts, lost


def choose_moduli(bound, modulus_bits):
    """Choose distinct primes with product > 2 * bound for signed recovery."""
    moduli, product = [], 1
    for m in range((1 << modulus_bits) - 1, 1, -1):
        if any(m % d == 0 for d in range(2, math.isqrt(m) + 1)):
            continue
        moduli.append(m)
        product *= m
        if product > 2 * bound:
            return moduli
    raise ValueError("Not enough moduli for this range; try modulus_bits=16")


def split_limbs(residues):
    """Write residues as d0 + 128*d1 + ... with signed INT8 digits."""
    remaining, signs = np.abs(residues), np.sign(residues)
    limbs = []
    while np.any(remaining):
        limbs.append(np.asarray(signs * (remaining % 128), dtype=np.int8))
        remaining //= 128
    return limbs or [np.zeros(residues.shape, dtype=np.int8)]


def crt(residues, moduli):
    """Recover the signed integer in [-M/2, M/2), where M = prod(moduli)."""
    total, result = math.prod(moduli), 0
    for residue, modulus in zip(residues, moduli):
        partial = total // modulus
        # This weight is 1 modulo this modulus and 0 modulo all the others.
        weight = partial * pow(partial, -1, modulus)
        result += int(residue) * weight
    result %= total
    return result - total if 2 * result >= total else result


def round_fp64(value):
    """Round an exact Fraction once, avoiding intermediate floating overflow."""
    try:
        return float(value)
    except OverflowError:
        return -math.inf if value < 0 else math.inf


def fp64_matmul(a, b, *, exact=False, modulus_bits=8):
    """Print the four stages and return the FP64 result.

    exact=False uses the paper-style 53-bit truncation. exact=True preserves
    every input bit. Eight-bit moduli need one INT8 limb; 16-bit moduli show
    how to split larger residues. Inputs must be finite, real FP64 matrices.
    """
    a, b = np.asarray(a), np.asarray(b)
    if any(np.iscomplexobj(x) for matrix in (a, b) for x in matrix.flat):
        raise ValueError("Inputs must be real")
    a, b = a.astype(np.float64), b.astype(np.float64)
    if any(x.ndim != 2 or not x.size or not np.isfinite(x).all() for x in (a, b)):
        raise ValueError("Inputs must be nonempty, finite 2D matrices")
    if a.shape[1] != b.shape[0] or modulus_bits not in (8, 16):
        raise ValueError("Inner dimensions must match; modulus_bits must be 8 or 16")
    if a.shape[1] * 127**2 > np.iinfo(np.int32).max:
        raise ValueError("Inner dimension is too large for safe INT32 accumulation")

    print("\n1. Scale FP64 inputs into integers")
    ai, row_shifts, lost_a = encode_rows(a, exact)
    bt, col_shifts, lost_b = encode_rows(b.T, exact)
    bi = bt.T  # Encoding rows of B.T gives one scale per column of B.
    print(f"A_int = trunc(A * row scales 2**{row_shifts}):\n{ai}")
    print(f"B_int = trunc(B * column scales 2**{col_shifts}):\n{bi}")
    print(f"Input values losing bits: {lost_a + lost_b}")

    print("\n2. Reduce modulo primes and split into base-128 INT8 limbs")
    bound = a.shape[1] * max(abs(x) for x in ai.flat) * max(abs(x) for x in bi.flat)
    moduli = choose_moduli(bound, modulus_bits)
    print(f"Moduli: {moduli}; their product exceeds 2 * the output bound.")
    print("Each residue is limb[0] + 128*limb[1] + ...; digits lie in [-127, 127].")

    print("\n3. Multiply INT8 limbs with INT32 accumulation on CPU")
    channels, calls = [], 0
    for m in moduli:
        # Balanced residues keep magnitudes small: 37 modulo 13 becomes -2.
        a_limbs = split_limbs((ai + m // 2) % m - m // 2)
        b_limbs = split_limbs((bi + m // 2) % m - m // 2)
        residue = np.zeros((a.shape[0], b.shape[1]), dtype=object)
        for i, a_limb in enumerate(a_limbs):
            for j, b_limb in enumerate(b_limbs):
                partial = torch._int_mm(torch.from_numpy(a_limb), torch.from_numpy(b_limb))
                # Combine limb products as Python integers, avoiding INT32 overflow.
                residue = (residue + partial.numpy().astype(object) * 128**(i + j)) % m
                calls += 1
        channels.append(residue)
        print(f"mod {m}: {len(a_limbs)} x {len(b_limbs)} GEMMs -> {residue.tolist()}")

    print("\n4. Reconstruct with signed CRT, undo scaling, and round once to FP64")
    integers = np.empty((a.shape[0], b.shape[1]), dtype=object)
    result = np.empty(integers.shape, dtype=np.float64)
    for i, j in np.ndindex(result.shape):
        integers[i, j] = crt([c[i, j] for c in channels], moduli)
        value = Fraction(integers[i, j]) * Fraction(2)**(-row_shifts[i] - col_shifts[j])
        result[i, j] = round_fp64(value)
    assert np.array_equal(integers, ai @ bi), "CRT integer reconstruction failed"
    print(f"Recovered integer product:\n{integers}")
    print(f"Recovered FP64 result ({calls} INT8 GEMMs):\n{result}")
    if lost_a + lost_b:
        print("Encoding lost input bits; exact CRT cannot recover them. Try exact=True.")
    return result


def main():
    np.set_printoptions(precision=17, linewidth=120)
    a = np.array([[1.25, -2.5, 0.125], [0.5, 3.25, -1.75]], dtype=np.float64)
    b = np.array([[2.0, -0.5], [1.5, 4.0], [-2.0, 0.25]], dtype=np.float64)
    # To observe truncation, use np.array([[1.0, 2.0**-60]]) for A
    # and np.array([[0.0], [1.0]]) for B.
    # Set exact=True to preserve all bits, or modulus_bits=16 to split residues.
    print(f"A (FP64):\n{a}\nB (FP64):\n{b}")
    result = fp64_matmul(a, b, exact=False, modulus_bits=8)

    # Independent reference: multiply original inputs exactly, then round once.
    reference = np.empty(result.shape)
    for i, j in np.ndindex(reference.shape):
        value = sum(Fraction(float(a[i, k])) * Fraction(float(b[k, j]))
                    for k in range(a.shape[1]))
        reference[i, j] = round_fp64(value)
    print(f"\nExact reference, rounded once:\n{reference}")
    print(f"Matches exact reference: {np.array_equal(result, reference)}")
    print(f"Native FP64 matmul (intermediate sums may round differently):\n{a @ b}")


if __name__ == "__main__":
    main()
