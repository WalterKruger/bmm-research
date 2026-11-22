# Fold Transformation Pseudocode

Some folds require a transformation too complex to be represented in the table so they will be detailed here. These are the `f()` part of the table.

These have been verified to be equivalent using a fuzzer.

[Intrinsics implementation](source/fold_calculation.h)

## Column matrix AND to square matrix

| Input | Equivalent |
| :--- | :--- |
| `BMAC#(x, y & splat16(C), z)` | `BMAC#(x, y, f(z, C))` |

```text
i256 eqvSquareMatrixForMaskedColumn(i256 srcMatrix, i16 mask) {
    i256 res = 0

    for i FROM 0...15 {
        res.i16[i] = mask.bit[i]? srcMatrix.i16[i] : 0
    }

    return res
}
```

Alternative:

```llvm
;; 0bPONMLKJIHGFEDCBA => 0bPP...BBAAAAAAAAAAAAAAAA
%sqrMask = scalebitmask i16 %mask to i256
%eqvSqrMat = and i256 %sqrMask, %srcMat
```

## Nested BMAC fold

| Input | Equivalent |
| :--- | :--- |
| `BMAC#(0, BMAC#(0, x, y1), y2)` | `BMAC#(0, x, BMAC#(0, y1, y2))` |

```text
i256 foldNestedMatrix(i256 subMatrix, i256 superMatrix) {
    i256 res = 0

    for i FROM 0...15 {
        i16 curRow = superMatrix.i16[i]

        for j FROM 0...15 {
            res.i16[j] ⊕= splat1to16(subMatrix.i16[j].bit[i]) & curRow 
        }
    }

    return res
}
```

This is equivalent to doing a conditional reduction for every element:

```C
res.i16[i] = _mm256_mask_reduce_or_epi16(_mm256_extract_epi16(subMatrix, i), superMatrix);
```

...which is exactly what the bit-matrix multiplies do:

```text
foldedMatrix = BMAC#(0, subMatrix, superMatrix)
```

## GFNI matrix to BMACXOR

| Input | Equivalent |
| :--- | :--- |
| `GF2P8AFFINEQB(x, y, imm8)` | `BMACXOR(splat8(imm8), x, f(y))` |

```text
i256 gfniMatrixToBMM(i64 gfniMatrix) {
    i256 res = 0

    for i FROM 0...7 {
        for j FROM 0...7 {
            // Upper 8 unchanged
            res.i16[i].bit[j] = gfniMatrix.i8[7 - j].bit[i]
        }
    }

    res.i128[1] = res.i128[0] << 8
    return res
}
```
