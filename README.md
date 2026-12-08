# ts-matrix-lu-decomposition

A small TypeScript/JavaScript library for LU decomposition of square matrices with partial pivoting, for solving linear systems and computing determinants.

## Usage

```js
import { luDecompose, solve, determinant } from './src/index.js';

const A = [
  [2, 1],
  [1, 3],
];
const b = [5, 10];

const { lu, pivots, parity } = luDecompose(A);
const x = solve({ lu, pivots, parity }, b);
console.log(x); // [1, 3]

const det = determinant(A);
console.log(det); // 5
```

## Why this library exists

Many small JavaScript projects need to solve a linear system or compute a determinant without pulling in a large numerical library. LU decomposition with partial pivoting is the standard direct method: it is numerically stable, runs in O(n^3), and reuses the factorization for multiple right-hand sides. The trade-off is that it only works for square matrices and does not handle rank-deficient systems gracefully beyond throwing an error when a zero pivot is encountered. We chose to return the combined L/U matrix in a single array to keep the API simple and memory-efficient; the lower triangle stores L with an implicit unit diagonal, and the upper triangle stores U.

## Awkward edge

The decomposition is computed in-place on a copy of the input, but the combined `lu` matrix is not a standard matrix format. When you need L and U separately, you must extract them as shown in the tests. Also, the `solve` function expects the exact object returned by `luDecompose`; passing a hand-built object with mismatched `pivots` will produce incorrect results.
