#include <immintrin.h>
#include <stdint.h>

#ifdef _MSC_VER
#define _mm256_bmacor16x16x16 _mm256_bmacor16x16x16_epi16
#define _mm256_bmacxor16x16x16 _mm256_bmacxor16x16x16_epi16
#endif

__m256i _mm256_bmacor16x16x16(__m256i, __m256i, __m256i);
__m256i _mm256_bmacxor16x16x16(__m256i, __m256i, __m256i);




// Returns the BMAC# square matrix that acts like the column has already been masked
__m256i maskSqrMatrix(__m256i matrix, uint16_t mask) {
    const __m256i INCREASING = _mm256_setr_epi16(
        1<<0, 1<<1, 1<<2, 1<<3, 1<<4, 1<<5, 1<<6, 1<<7, 1<<8, 1<<9, 1<<10, 1<<11, 1<<12, 1<<13, 1<<14, 1<<15
    );

    __m256i matMask = _mm256_andnot_si256(_mm256_set1_epi16(mask), INCREASING);
    matMask = _mm256_cmpeq_epi16(matMask, _mm256_setzero_si256()); // AVX512: _mm256_movm_epi16

    return _mm256_and_si256(matrix, matMask);
}



// Returns the BMACXOR matrix that performs the same operation as GF2P8AFFINEQB
// (Acts like one 64-bit GFNI matrix is splat to 256)
__m256i getGFNIAsBMACXORMatrix(uint64_t matrix) {
    const __m128i COLUMN_TO_ROW = _mm_cvtsi64_si128(0x8040201008040201ull);

    // The i-th bit from every byte (most significant to least) is gathered into the i-th output byte
    // See: https://chessprogramming.org/Flipping_Mirroring_and_Rotating#FlipabouttheDiagonal
    __m128i transpose = _mm_gf2p8affine_epi64_epi8(COLUMN_TO_ROW, _mm_cvtsi64_si128(matrix), 0);

    // Place matrix into the least & most significant quadrants
    // (Each quadrant/128-bits theoretically can perform a different GFNI transform)
    __m128i transZExt = _mm_cvtepu8_epi16(transpose);
    __m256i bmmMatrix = _mm256_inserti128_si256(_mm256_castsi128_si256(transZExt), _mm_slli_epi16(transZExt, 8), 1);

    return bmmMatrix;
}



// Returns the BMACOR matrix that performs the same operation as a nested transform
// (See `bmm_emulation.h` for non BMM targets)
__m256i foldNestedBMACORMatrix(__m256i subMatrix, __m256i superMatrix) {
    // Replace with `BMACXOR` for XOR version
    return _mm256_bmacor16x16x16(_mm256_setzero_si256(), subMatrix, superMatrix);
}
