import { test } from 'node:test';
import assert from 'node:assert/strict';
import { luDecompose, solve, determinant } from '../src/core.js';

/**
 * Helper: multiply two matrices.
 */
function matMul(a, b) {
  const n = a.length;
  const m = b[0].length;
  const p = b.length;
  const result = Array.from({ length: n }, () => new Array(m).fill(0));
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < m; j++) {
      let sum = 0;
      for (let k = 0; k < p; k++) {
        sum += a[i][k] * b[k][j];
      }
      result[i][j] = sum;
    }
  }
  return result;
}

/**
 * Helper: reconstruct L and U from the combined lu matrix.
 */
function extractLU(lu) {
  const n = lu.length;
  const L = Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => (i > j ? lu[i][j] : i === j ? 1 : 0))
  );
  const U = Array.from({ length: n }, (_, i) =>
    Array.from({ length: n }, (_, j) => (i <= j ? lu[i][j] : 0))
  );
  return { L, U };
}

/**
 * Helper: apply the permutation defined by pivots to a matrix.
 */
function applyPermutation(pivots, matrix) {
  const n = matrix.length;
  const permuted = matrix.map((row) => row.slice());
  for (let i = 0; i < n; i++) {
    const p = pivots[i];
    if (p !== i) {
      const tmp = permuted[i];
      permuted[i] = permuted[p];
      permuted[p] = tmp;
    }
  }
  return permuted;
}

/**
 * Helper: check that two matrices are equal within a tolerance.
 */
function assertMatrixClose(actual, expected, eps = 1e-10) {
  assert.equal(actual.length, expected.length);
  for (let i = 0; i < actual.length; i++) {
    assert.equal(actual[i].length, expected[i].length);
    for (let j = 0; j < actual[i].length; j++) {
      assert.ok(
        Math.abs(actual[i][j] - expected[i][j]) < eps,
        `Element [${i}][${j}] differs: got ${actual[i][j]}, want ${expected[i][j]}`
      );
    }
  }
}

test('luDecompose reconstructs PA = LU for a 2x2 matrix', () => {
  const A = [
    [4, 3],
    [6, 3],
  ];
  const { lu, pivots } = luDecompose(A);
  const { L, U } = extractLU(lu);
  const PA = applyPermutation(pivots, A);
  const LU = matMul(L, U);
  assertMatrixClose(LU, PA);
});

test('luDecompose handles a matrix that requires a row swap', () => {
  const A = [
    [0, 1],
    [1, 0],
  ];
  const { lu, pivots, parity } = luDecompose(A);
  assert.deepEqual(pivots, [1, 1]);
  assert.equal(parity, -1);
  const { L, U } = extractLU(lu);
  const PA = applyPermutation(pivots, A);
  const LU = matMul(L, U);
  assertMatrixClose(LU, PA);
});

test('luDecompose returns correct pivots for a 3x3 matrix', () => {
  const A = [
    [1, 2, 3],
    [4, 5, 6],
    [7, 8, 10],
  ];
  const { lu, pivots } = luDecompose(A);
  const { L, U } = extractLU(lu);
  const PA = applyPermutation(pivots, A);
  const LU = matMul(L, U);
  assertMatrixClose(LU, PA);
});

test('solve solves a simple 2x2 system', () => {
  const A = [
    [2, 1],
    [1, 3],
  ];
  const b = [5, 10];
  const { lu, pivots, parity } = luDecompose(A);
  const x = solve({ lu, pivots, parity }, b);
  assert.ok(Math.abs(x[0] - 1) < 1e-10);
  assert.ok(Math.abs(x[1] - 3) < 1e-10);
});

test('solve handles a system that requires pivoting', () => {
  const A = [
    [0, 2],
    [1, 3],
  ];
  const b = [4, 5];
  const { lu, pivots, parity } = luDecompose(A);
  const x = solve({ lu, pivots, parity }, b);
  // Expected solution: x = [ -1, 2 ]
  assert.ok(Math.abs(x[0] + 1) < 1e-10);
  assert.ok(Math.abs(x[1] - 2) < 1e-10);
});

test('solve throws when the matrix is singular', () => {
  const A = [
    [1, 2],
    [2, 4],
  ];
  const b = [3, 6];
  const { lu, pivots, parity } = luDecompose(A);
  assert.throws(() => solve({ lu, pivots, parity }, b), /singular/);
});

test('solve throws when b has the wrong length', () => {
  const A = [
    [1, 0],
    [0, 1],
  ];
  const { lu, pivots, parity } = luDecompose(A);
  assert.throws(() => solve({ lu, pivots, parity }, [1, 2, 3]), /length/);
});

test('determinant computes the determinant of a 2x2 matrix', () => {
  const A = [
    [1, 2],
    [3, 4],
  ];
  const det = determinant(A);
  assert.ok(Math.abs(det - (-2)) < 1e-10);
});

test('determinant computes the determinant of a 3x3 matrix', () => {
  const A = [
    [6, 1, 1],
    [4, -2, 5],
    [2, 8, 7],
  ];
  const det = determinant(A);
  assert.ok(Math.abs(det - (-306)) < 1e-10);
});

test('determinant of a singular matrix is zero', () => {
  const A = [
    [1, 2],
    [2, 4],
  ];
  const det = determinant(A);
  assert.ok(Math.abs(det) < 1e-10);
});

test('luDecompose throws on non-square matrix', () => {
  const A = [
    [1, 2, 3],
    [4, 5, 6],
  ];
  assert.throws(() => luDecompose(A), /square/);
});

test('luDecompose throws on empty matrix', () => {
  assert.throws(() => luDecompose([]), /non-empty/);
});
