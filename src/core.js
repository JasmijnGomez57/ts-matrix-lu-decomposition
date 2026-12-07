/**
 * LU decomposition of a square matrix with partial pivoting.
 *
 * The decomposition satisfies P * A = L * U, where P is a permutation matrix,
 * L is unit lower triangular, and U is upper triangular. This is the standard
 * approach for solving Ax = b robustly; partial pivoting keeps the multipliers
 * bounded, which limits growth in rounding error.
 *
 * We return a single object containing the combined L and U factors (stored in
 * one matrix to save space), the pivot vector, and the parity of the row swaps.
 * The parity is needed for the sign of the determinant.
 */

/**
 * Decompose a square matrix into lower and upper triangular factors.
 *
 * @param {number[][]} matrix - n x n matrix of numbers.
 * @returns {{lu: number[][], pivots: number[], parity: number}}
 *   lu: combined matrix where the lower triangle (below the diagonal) holds L
 *       (with implicit unit diagonal) and the upper triangle holds U.
 *   pivots: array of length n where pivots[i] is the column index that was
 *           swapped with row i at step i. This defines the permutation P.
 *   parity: 1 if the number of row swaps is even, -1 if odd.
 * @throws {Error} if the matrix is not square or is empty.
 */
export function luDecompose(matrix) {
  const n = matrix.length;
  if (n === 0) {
    throw new Error('Matrix must be non-empty');
  }
  for (let i = 0; i < n; i++) {
    if (matrix[i].length !== n) {
      throw new Error('Matrix must be square');
    }
  }

  // Work on a copy so we do not mutate the caller's matrix.
  const lu = matrix.map((row) => row.slice());
  const pivots = new Array(n);
  let parity = 1;

  for (let k = 0; k < n; k++) {
    // Find the pivot: the row with the largest absolute value in column k
    // at or below the diagonal. Partial pivoting is essential for numerical
    // stability; without it, small pivots can cause large errors.
    let maxVal = Math.abs(lu[k][k]);
    let pivotRow = k;
    for (let i = k + 1; i < n; i++) {
      const val = Math.abs(lu[i][k]);
      if (val > maxVal) {
        maxVal = val;
        pivotRow = i;
      }
    }

    if (maxVal === 0) {
      // The matrix is singular. We still return a decomposition, but the
      // caller should be aware that solving will fail or produce Infinity/NaN.
      // We could throw, but returning the decomposition is more flexible.
      // We record the pivot as the current row (no swap).
      pivots[k] = k;
      continue;
    }

    if (pivotRow !== k) {
      // Swap rows k and pivotRow in lu.
      const tmp = lu[k];
      lu[k] = lu[pivotRow];
      lu[pivotRow] = tmp;
      parity = -parity;
    }
    pivots[k] = pivotRow;

    const pivot = lu[k][k];
    for (let i = k + 1; i < n; i++) {
      // Multiplier for row i.
      const factor = lu[i][k] / pivot;
      lu[i][k] = factor; // Store L in the lower triangle.
      for (let j = k + 1; j < n; j++) {
        lu[i][j] -= factor * lu[k][j];
      }
    }
  }

  return { lu, pivots, parity };
}

/**
 * Solve the linear system A x = b using a precomputed LU decomposition.
 *
 * @param {{lu: number[][], pivots: number[], parity: number}} decomposition
 *   Result from luDecompose.
 * @param {number[]} b - Right-hand side vector of length n.
 * @returns {number[]} Solution vector x.
 * @throws {Error} if the decomposition is invalid or b has the wrong length.
 */
export function solve(decomposition, b) {
  const { lu, pivots } = decomposition;
  const n = lu.length;
  if (b.length !== n) {
    throw new Error('Right-hand side vector has incorrect length');
  }

  // Apply the permutation to b. pivots[i] gives the row that was swapped into
  // position i, so we build the permuted vector by following the swaps.
  const pb = b.slice();
  for (let i = 0; i < n; i++) {
    const p = pivots[i];
    if (p !== i) {
      const tmp = pb[i];
      pb[i] = pb[p];
      pb[p] = tmp;
    }
  }

  // Forward substitution: solve L y = P b. L has unit diagonal.
  const y = new Array(n);
  for (let i = 0; i < n; i++) {
    let sum = pb[i];
    for (let j = 0; j < i; j++) {
      sum -= lu[i][j] * y[j];
    }
    y[i] = sum;
  }

  // Back substitution: solve U x = y.
  const x = new Array(n);
  for (let i = n - 1; i >= 0; i--) {
    let sum = y[i];
    for (let j = i + 1; j < n; j++) {
      sum -= lu[i][j] * x[j];
    }
    const diag = lu[i][i];
    if (diag === 0) {
      throw new Error('Matrix is singular; cannot solve');
    }
    x[i] = sum / diag;
  }

  return x;
}

/**
 * Compute the determinant of a matrix using its LU decomposition.
 *
 * The determinant is the product of the diagonal of U times the parity of
 * the row swaps. This avoids the O(n!) cost of the cofactor expansion.
 *
 * @param {number[][]} matrix - Square matrix.
 * @returns {number} Determinant.
 */
export function determinant(matrix) {
  const { lu, parity } = luDecompose(matrix);
  let det = parity;
  for (let i = 0; i < lu.length; i++) {
    det *= lu[i][i];
  }
  return det;
}
