import test from 'node:test';
import assert from 'node:assert/strict';
import {
  CELLS,
  HEIGHT,
  WIDTH,
  WIN_WINDOWS,
  applyMove,
  createEmptyPosition,
  formatPlace,
  getLegalColumns,
  mirrorColumn,
  replayMoves,
} from './rules';

test('board geometry and winning window count match 9x7 Connect-5', () => {
  assert.equal(WIDTH, 9);
  assert.equal(HEIGHT, 7);
  assert.equal(CELLS, 63);
  assert.equal(WIN_WINDOWS.length, 92);
});

test('gravity stacks stones bottom-up and rejects full columns', () => {
  let pos = createEmptyPosition();
  for (let r = 0; r < HEIGHT; r++) {
    pos = applyMove(pos, 4);
  }
  assert.equal(pos.heights[4], HEIGHT);
  assert.equal(getLegalColumns(pos).includes(4), false);
  assert.throws(() => applyMove(pos, 4), /full/);
});

test('detects horizontal, vertical, and diagonal 5-in-a-row wins', () => {
  // Horizontal win on row 0 by Player 1
  const hPos = replayMoves([1, 1, 2, 2, 3, 3, 4, 4, 5]);
  assert.equal(hPos.winner, 1);
  assert.equal(hPos.isTerminal, true);
  assert.equal(hPos.winningLine?.length, 5);

  // Vertical win in col 0 by Player 1
  const vPos = replayMoves([0, 1, 0, 1, 0, 1, 0, 1, 0]);
  assert.equal(vPos.winner, 1);
  assert.equal(vPos.isTerminal, true);
  assert.deepEqual(vPos.winningLine, [
    [0, 0],
    [0, 1],
    [0, 2],
    [0, 3],
    [0, 4],
  ]);

  // Diagonal up-right win by Player 2: (1,1), (2,2), (3,3), (4,4), (5,5)
  const diagMoves = [
    1, 1, // col1: P1@(1,0), P2@(1,1)
    2, 3, // col2: P1@(2,0), P2@(3,0)
    2, 2, // col2: P1@(2,1), P2@(2,2)
    3, 7, // col3: P1@(3,1), P2@(7,0)
    3, 3, // col3: P1@(3,2), P2@(3,3)
    4, 4, // col4: P1@(4,0), P2@(4,1)
    4, 4, // col4: P1@(4,2), P2@(4,3)
    8, 4, // col8: P1@(8,0), P2@(4,4)
    5, 5, // col5: P1@(5,0), P2@(5,1)
    5, 5, // col5: P1@(5,2), P2@(5,3)
    5, 5, // col5: P1@(5,4), P2@(5,5) -> P2 completes (1,1)-(5,5)
  ];
  const dPos = replayMoves(diagMoves);
  assert.equal(dPos.winner, 2);
  assert.equal(dPos.isTerminal, true);
  assert.deepEqual(dPos.winningLine, [
    [1, 1],
    [2, 2],
    [3, 3],
    [4, 4],
    [5, 5],
  ]);
});

test('detects full-board draw with no 5-in-a-row', () => {
  const moves = [
    5, 8, 5, 3, 7, 3, 2, 6, 8, 1, 8, 2, 1, 0, 1, 2, 4, 0, 1, 0, 8, 8, 8, 7, 7, 5, 7, 5, 3, 4, 5, 2,
    8, 2, 4, 0, 4, 4, 6, 7, 3, 4, 6, 5, 6, 6, 1, 5, 2, 3, 0, 7, 2, 4, 0, 6, 7, 6, 0, 1, 3, 1, 3,
  ];
  assert.equal(moves.length, CELLS);
  const drawPos = replayMoves(moves);
  assert.equal(drawPos.ply, CELLS);
  assert.equal(drawPos.winner, null);
  assert.equal(drawPos.isDraw, true);
  assert.equal(drawPos.isTerminal, true);
});

test('rejects invalid columns and moves after terminal state', () => {
  assert.throws(() => replayMoves([-1]), /Invalid column/);
  assert.throws(() => replayMoves([9]), /Invalid column/);
  assert.throws(() => replayMoves([1, 1, 2, 2, 3, 3, 4, 4, 5, 0]), /ended/);
});

test('algebraic coordinate formatting and horizontal mirror symmetry', () => {
  assert.equal(formatPlace(4, 0), 'E1');
  assert.equal(formatPlace(0, 6), 'A7');
  assert.equal(formatPlace(8, 3), 'I4');
  assert.equal(mirrorColumn(0), 8);
  assert.equal(mirrorColumn(4), 4);
  assert.equal(mirrorColumn(3), 5);
});
