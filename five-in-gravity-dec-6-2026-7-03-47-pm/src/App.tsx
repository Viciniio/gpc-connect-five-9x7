import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { RotateCcw, Undo2, Volume2, VolumeX } from 'lucide-react';
import BoardCanvas from './components/BoardCanvas';
import {
  COL_LABELS,
  GamePosition,
  HEIGHT,
  Player,
  WIDTH,
  applyMove,
  createEmptyPosition,
  formatPlace,
  replayMoves,
} from './game/rules';
import { soundFX } from './utils/sound';

type GamePhase = 'title' | 'playing' | 'gameover';

interface MoveApiResponse {
  move: number;
  row: number;
  place: string;
  score: number;
  depth: number;
  nodes: number;
  nps: number;
  thinkingMs: number;
  source: string;
  winner: Player | null;
  winningLine: [number, number][] | null;
  isDraw: boolean;
  isTerminal: boolean;
}

interface MatchSummary {
  winner: Player | null;
  isDraw: boolean;
  ply: number;
  lastPlace: string;
  humanSide: Player;
}

export default function App() {
  const [phase, setPhase] = useState<GamePhase>(() => {
    if (typeof window !== 'undefined') {
      const params = new URLSearchParams(window.location.search);
      if (params.get('autostart') === '1') return 'playing';
    }
    return 'title';
  });
  const [humanSide, setHumanSide] = useState<Player>(1);
  const [position, setPosition] = useState<GamePosition>(() => createEmptyPosition());
  const [hoverCol, setHoverCol] = useState<number | null>(null);
  const [isThinking, setIsThinking] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [muted, setMuted] = useState<boolean>(false);
  const [lastMove, setLastMove] = useState<{ col: number; row: number; player: Player } | null>(null);
  const [summary, setSummary] = useState<MatchSummary | null>(null);
  const [inspectingBoard, setInspectingBoard] = useState<boolean>(false);
  const [gridLayout, setGridLayout] = useState<{ leftPx: number; widthPx: number } | null>(null);

  const matchEpochRef = useRef<number>(0);
  const abortRef = useRef<AbortController | null>(null);

  const computerSide: Player = humanSide === 1 ? 2 : 1;
  const isHumanTurn = phase === 'playing' && !position.isTerminal && position.toMove === humanSide && !isThinking;

  // Sync body dataset state for testability and shell coherence
  useEffect(() => {
    document.body.dataset.state = phase;
  }, [phase]);

  const cancelPendingAi = useCallback(() => {
    matchEpochRef.current += 1;
    if (abortRef.current) {
      abortRef.current.abort();
      abortRef.current = null;
    }
    setIsThinking(false);
  }, []);

  const finalizeIfTerminal = useCallback(
    (nextPos: GamePosition, moveCol: number, moveRow: number, sideHuman: Player) => {
      if (!nextPos.isTerminal) return;
      const snapshot: MatchSummary = {
        winner: nextPos.winner,
        isDraw: nextPos.isDraw,
        ply: nextPos.ply,
        lastPlace: formatPlace(moveCol, moveRow),
        humanSide: sideHuman,
      };
      setSummary(snapshot);
      setInspectingBoard(false);

      if (nextPos.isDraw) {
        soundFX.playOutcome('draw');
      } else if (nextPos.winner === sideHuman) {
        soundFX.playOutcome('win');
      } else {
        soundFX.playOutcome('loss');
      }

      // Brief 350ms beat so player sees the final stone drop and winning line highlight
      const epoch = matchEpochRef.current;
      window.setTimeout(() => {
        if (matchEpochRef.current === epoch) {
          setPhase('gameover');
        }
      }, 350);
    },
    []
  );

  const requestComputerMove = useCallback(
    async (currentPos: GamePosition, sideHuman: Player, epoch: number) => {
      if (currentPos.isTerminal) return;
      setIsThinking(true);
      setErrorMsg(null);

      const controller = new AbortController();
      abortRef.current = controller;

      try {
        const res = await fetch('/api/move', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ moves: currentPos.moves, budgetMs: 5600 }),
          signal: controller.signal,
        });
        if (!res.ok) {
          const data = (await res.json().catch(() => ({}))) as { error?: string };
          throw new Error(data.error || 'Engine request failed');
        }
        const data = (await res.json()) as MoveApiResponse;
        if (matchEpochRef.current !== epoch) return;

        const aiPlayer = currentPos.toMove;
        const row = currentPos.heights[data.move];
        const nextPos = applyMove(currentPos, data.move);

        setPosition(nextPos);
        setLastMove({ col: data.move, row, player: aiPlayer });
        setIsThinking(false);
        soundFX.playDrop(true);
        finalizeIfTerminal(nextPos, data.move, row, sideHuman);
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') return;
        if (matchEpochRef.current !== epoch) return;
        setIsThinking(false);
        setErrorMsg(err instanceof Error ? err.message : 'Unable to reach move engine');
      }
    },
    [finalizeIfTerminal]
  );

  const startMatch = useCallback(
    (sideHuman: Player = humanSide) => {
      cancelPendingAi();
      const empty = createEmptyPosition();
      setHumanSide(sideHuman);
      setPosition(empty);
      setLastMove(null);
      setSummary(null);
      setErrorMsg(null);
      setHoverCol(null);
      setInspectingBoard(false);
      setPhase('playing');

      if (document.activeElement instanceof HTMLElement) {
        document.activeElement.blur();
      }

      if (sideHuman === 2) {
        const epoch = matchEpochRef.current;
        void requestComputerMove(empty, sideHuman, epoch);
      } else {
        void fetch('/api/ponder', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ moves: [] }),
        }).catch(() => {});
      }
    },
    [cancelPendingAi, humanSide, requestComputerMove]
  );

  // Trigger opening move if loaded with ?autostart=1 and computer starts
  useEffect(() => {
    if (phase === 'playing' && position.ply === 0 && humanSide === 2 && !isThinking) {
      const epoch = matchEpochRef.current;
      void requestComputerMove(position, humanSide, epoch);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const handleHumanDrop = useCallback(
    (col: number) => {
      if (!isHumanTurn) return;
      if (col < 0 || col >= WIDTH || position.heights[col] >= HEIGHT) return;

      const row = position.heights[col];
      const nextPos = applyMove(position, col);
      setPosition(nextPos);
      setLastMove({ col, row, player: humanSide });
      setHoverCol(null);
      setErrorMsg(null);
      soundFX.playDrop(false);

      if (nextPos.isTerminal) {
        finalizeIfTerminal(nextPos, col, row, humanSide);
        return;
      }

      const epoch = matchEpochRef.current;
      void requestComputerMove(nextPos, humanSide, epoch);
    },
    [finalizeIfTerminal, humanSide, isHumanTurn, position, requestComputerMove]
  );

  const canUndo = useMemo(() => {
    if (phase !== 'playing' || isThinking) return false;
    // Allow undoing back to human's previous turn
    if (humanSide === 1) return position.moves.length >= 2;
    return position.moves.length >= 3;
  }, [humanSide, isThinking, phase, position.moves.length]);

  const handleUndo = useCallback(() => {
    if (!canUndo) return;
    cancelPendingAi();
    const targetLen = position.moves.length - 2;
    const trimmed = position.moves.slice(0, targetLen);
    const restored = replayMoves(trimmed);

    let restoredLast: { col: number; row: number; player: Player } | null = null;
    if (trimmed.length > 0) {
      const prev = replayMoves(trimmed.slice(0, -1));
      const lc = trimmed[trimmed.length - 1];
      restoredLast = {
        col: lc,
        row: prev.heights[lc],
        player: prev.toMove,
      };
    }

    setPosition(restored);
    setLastMove(restoredLast);
    setSummary(null);
    setErrorMsg(null);
    if (!restored.isTerminal) {
      void fetch('/api/ponder', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ moves: restored.moves }),
      }).catch(() => {});
    }
  }, [canUndo, cancelPendingAi, position.moves]);

  const toggleMute = useCallback(() => {
    setMuted((prev) => {
      const next = !prev;
      soundFX.setMuted(next);
      return next;
    });
  }, []);

  const returnToTitle = useCallback(() => {
    cancelPendingAi();
    setPosition(createEmptyPosition());
    setLastMove(null);
    setSummary(null);
    setErrorMsg(null);
    setInspectingBoard(false);
    setPhase('title');
  }, [cancelPendingAi]);

  // Global keyboard shortcuts
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (phase === 'title') {
        if (e.key === 'Enter' || e.key === ' ') {
          e.preventDefault();
          startMatch(humanSide);
        }
        return;
      }

      if (e.key === 'm' || e.key === 'M') {
        e.preventDefault();
        toggleMute();
        return;
      }

      if (phase === 'gameover') {
        if (e.key === 'Enter') {
          e.preventDefault();
          startMatch(humanSide);
        }
        return;
      }

      if (phase !== 'playing') return;

      if (e.key >= '1' && e.key <= '9') {
        e.preventDefault();
        handleHumanDrop(Number(e.key) - 1);
      } else if (e.key === 'ArrowLeft') {
        e.preventDefault();
        setHoverCol((c) => (c === null ? 4 : (c + WIDTH - 1) % WIDTH));
      } else if (e.key === 'ArrowRight') {
        e.preventDefault();
        setHoverCol((c) => (c === null ? 4 : (c + 1) % WIDTH));
      } else if (e.key === 'Enter' && hoverCol !== null) {
        e.preventDefault();
        handleHumanDrop(hoverCol);
      } else if ((e.key === 'u' || e.key === 'U' || e.key === 'z' || e.key === 'Z') && canUndo) {
        e.preventDefault();
        handleUndo();
      }
    };

    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [canUndo, handleHumanDrop, handleUndo, hoverCol, humanSide, phase, startMatch, toggleMute]);

  const lastPlaceLabel = lastMove ? formatPlace(lastMove.col, lastMove.row) : '—';

  const statusText = useMemo(() => {
    if (phase === 'gameover' && summary) {
      if (summary.isDraw) return 'Draw · 63 Moves';
      return summary.winner === summary.humanSide ? 'You Win' : 'Computer Wins';
    }
    if (isThinking) return 'Computer Thinking…';
    if (position.isTerminal) {
      if (position.isDraw) return 'Draw';
      return position.winner === humanSide ? 'You Win' : 'Computer Wins';
    }
    return position.toMove === humanSide ? 'Your Turn' : 'Computer Turn';
  }, [humanSide, isThinking, phase, position.isDraw, position.isTerminal, position.toMove, position.winner, summary]);

  return (
    <main className="min-h-screen w-full flex flex-col items-center justify-center px-3 sm:px-6 py-4 bg-[#f4f6f8] text-slate-900">
      <div className="w-full max-w-[720px] flex flex-col items-center gap-3">
        {/* Unified Perimeter Control Dock (shown during active play and gameover) */}
        {phase !== 'title' && (
          <section
            aria-label="Match controls"
            className="w-full flex flex-wrap items-center justify-between gap-2.5 sm:gap-3 px-3.5 sm:px-4 py-2.5 bg-white border border-slate-200 rounded-xl shadow-sm"
          >
            <div className="flex items-center gap-2.5 sm:gap-3 min-w-0">
              <span
                aria-hidden="true"
                className={`inline-flex items-center justify-center w-6 h-6 rounded-full shrink-0 border ${
                  isThinking || (phase === 'playing' && position.toMove === computerSide)
                    ? 'bg-[#E11D48] border-[#9F1239] text-white'
                    : 'bg-[#2563EB] border-[#1D4ED8] text-white'
                }`}
              >
                {isThinking || (phase === 'playing' && position.toMove === computerSide) ? (
                  <svg viewBox="0 0 16 16" className="w-3 h-3" fill="none" stroke="currentColor" strokeWidth="2.2">
                    <path d="M4 4l8 8M12 4l-8 8" strokeLinecap="round" />
                  </svg>
                ) : (
                  <svg viewBox="0 0 16 16" className="w-3 h-3" fill="none" stroke="currentColor" strokeWidth="2.2">
                    <circle cx="8" cy="8" r="4" />
                  </svg>
                )}
              </span>

              <div className="flex items-center gap-2 text-sm min-w-0">
                <span className="font-semibold text-slate-900 whitespace-nowrap" data-testid="turn-status">
                  {statusText}
                </span>
                <span className="text-slate-300" aria-hidden="true">
                  ·
                </span>
                <span className="font-mono text-xs text-slate-600 tabular-nums whitespace-nowrap" data-testid="move-count">
                  Move {position.ply}
                </span>
                <span className="text-slate-300" aria-hidden="true">
                  ·
                </span>
                <span className="font-mono text-xs text-slate-600 tabular-nums whitespace-nowrap">
                  Last {lastPlaceLabel}
                </span>
              </div>
            </div>

            <div className="flex items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={handleUndo}
                disabled={!canUndo}
                className="inline-flex items-center gap-1.5 px-3 min-h-[44px] sm:min-h-[38px] text-xs font-medium rounded-lg border border-slate-200 bg-white text-slate-700 hover:bg-slate-50 disabled:opacity-40 disabled:cursor-not-allowed transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-600"
              >
                <Undo2 className="w-3.5 h-3.5" aria-hidden="true" />
                <span>Undo</span>
              </button>

              <button
                type="button"
                onClick={returnToTitle}
                className="inline-flex items-center gap-1.5 px-3 min-h-[44px] sm:min-h-[38px] text-xs font-medium rounded-lg border border-slate-200 bg-white text-slate-700 hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-600"
              >
                <RotateCcw className="w-3.5 h-3.5" aria-hidden="true" />
                <span>New Game</span>
              </button>

              <button
                type="button"
                onClick={toggleMute}
                aria-label={muted ? 'Unmute sound' : 'Mute sound'}
                className="inline-flex items-center justify-center w-11 h-11 sm:w-[38px] sm:h-[38px] rounded-lg border border-slate-200 bg-white text-slate-700 hover:bg-slate-50 transition-colors shrink-0 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-600"
              >
                {muted ? <VolumeX className="w-4 h-4" aria-hidden="true" /> : <Volume2 className="w-4 h-4" aria-hidden="true" />}
              </button>
            </div>
          </section>
        )}

        {/* Inline Error Notice if API fails */}
        {errorMsg && (
          <div
            role="alert"
            className="w-full px-4 py-2.5 text-sm text-rose-800 bg-rose-50 border border-rose-200 rounded-xl flex items-center justify-between gap-3"
          >
            <span>{errorMsg}</span>
            <button
              type="button"
              onClick={() => {
                const epoch = matchEpochRef.current;
                void requestComputerMove(position, humanSide, epoch);
              }}
              className="px-3 py-1.5 text-xs font-semibold rounded-lg bg-rose-700 text-white hover:bg-rose-800 whitespace-nowrap shrink-0"
            >
              Retry
            </button>
          </div>
        )}

        {/* Focal Board Stage */}
        <div className="relative w-full">
          <BoardCanvas
            position={position}
            humanSide={humanSide}
            hoverCol={hoverCol}
            interactive={isHumanTurn}
            lastMove={lastMove}
            onColumnHover={setHoverCol}
            onColumnSelect={handleHumanDrop}
            onGridLayout={setGridLayout}
          />

          {/* Title Screen Overlay Card (no backdrop-blur over canvas) */}
          {phase === 'title' && (
            <div className="fixed inset-0 z-20 flex items-center justify-center p-4 bg-slate-950/45">
              <div className="w-full max-w-md bg-white border border-slate-200 rounded-2xl shadow-xl p-6 sm:p-7 flex flex-col gap-5">
                <div className="flex items-center gap-3.5">
                  <svg viewBox="0 0 48 48" className="w-11 h-11 shrink-0" aria-hidden="true">
                    <rect x="2" y="2" width="44" height="44" rx="10" fill="#13222E" />
                    <circle cx="14" cy="34" r="4.2" fill="#2563EB" />
                    <circle cx="24" cy="24" r="4.2" fill="#2563EB" />
                    <circle cx="34" cy="14" r="4.2" fill="#2563EB" />
                    <circle cx="14" cy="24" r="4.2" fill="#E11D48" />
                    <circle cx="24" cy="34" r="4.2" fill="#E11D48" />
                    <circle cx="34" cy="24" r="4.2" fill="#E11D48" />
                  </svg>
                  <div>
                    <h1 className="font-display text-2xl font-bold tracking-tight text-slate-900">
                      Five in Gravity
                    </h1>
                    <p className="text-sm text-slate-600">
                      9×7 gravity board · Connect 5 in any direction
                    </p>
                  </div>
                </div>

                <div className="flex flex-col gap-2">
                  <span className="text-xs font-semibold text-slate-500">First Move</span>
                  <div className="grid grid-cols-2 gap-1.5 p-1 bg-slate-100 rounded-xl" role="radiogroup" aria-label="First player">
                    <button
                      type="button"
                      role="radio"
                      aria-checked={humanSide === 1}
                      onClick={() => setHumanSide(1)}
                      className={`min-h-[42px] px-3 py-2 text-sm font-semibold rounded-lg transition-colors whitespace-nowrap ${
                        humanSide === 1
                          ? 'bg-white text-slate-900 shadow-sm'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      You Start
                    </button>
                    <button
                      type="button"
                      role="radio"
                      aria-checked={humanSide === 2}
                      onClick={() => setHumanSide(2)}
                      className={`min-h-[42px] px-3 py-2 text-sm font-semibold rounded-lg transition-colors whitespace-nowrap ${
                        humanSide === 2
                          ? 'bg-white text-slate-900 shadow-sm'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      Computer Starts
                    </button>
                  </div>
                </div>

                <div className="flex items-center justify-between text-xs text-slate-600 px-1">
                  <span className="inline-flex items-center gap-2">
                    <span className="inline-flex items-center justify-center w-4 h-4 rounded-full bg-[#2563EB] text-white" aria-hidden="true">
                      <svg viewBox="0 0 12 12" className="w-2.5 h-2.5" fill="none" stroke="currentColor" strokeWidth="1.8">
                        <circle cx="6" cy="6" r="2.8" />
                      </svg>
                    </span>
                    <span>You (Ring)</span>
                  </span>
                  <span className="inline-flex items-center gap-2">
                    <span className="inline-flex items-center justify-center w-4 h-4 rounded-full bg-[#E11D48] text-white" aria-hidden="true">
                      <svg viewBox="0 0 12 12" className="w-2.5 h-2.5" fill="none" stroke="currentColor" strokeWidth="1.8">
                        <path d="M3.5 3.5l5 5M8.5 3.5l-5 5" strokeLinecap="round" />
                      </svg>
                    </span>
                    <span>Computer (Cross)</span>
                  </span>
                </div>

                <button
                  type="button"
                  data-start="true"
                  onClick={() => startMatch(humanSide)}
                  className="w-full min-h-[46px] px-5 py-2.5 text-sm font-semibold text-white bg-slate-900 hover:bg-slate-800 rounded-xl transition-colors focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-blue-600"
                >
                  Start Match
                </button>
              </div>
            </div>
          )}

          {/* Game Over Modal Card */}
          {phase === 'gameover' && summary && !inspectingBoard && (
            <div className="fixed inset-0 z-20 flex items-center justify-center p-4 bg-slate-950/45">
              <div
                role="dialog"
                aria-modal="true"
                aria-labelledby="gameover-title"
                className="w-full max-w-sm bg-white border border-slate-200 rounded-2xl shadow-xl p-6 flex flex-col gap-5"
              >
                <div>
                  <h2 id="gameover-title" className="font-display text-2xl font-bold text-slate-900">
                    {summary.isDraw
                      ? 'Match Drawn'
                      : summary.winner === summary.humanSide
                        ? 'You Win'
                        : 'Computer Wins'}
                  </h2>
                  <p className="text-sm text-slate-600 mt-1">
                    {summary.isDraw ? 'All 63 board cells filled without a 5-in-a-row.' : 'Five stones connected.'}
                  </p>
                </div>

                <div className="grid grid-cols-3 gap-2 py-3 border-y border-slate-100">
                  <div>
                    <div className="text-xs text-slate-500">Moves</div>
                    <div className="font-mono text-lg font-semibold text-slate-900 tabular-nums">
                      {summary.ply}
                    </div>
                  </div>
                  <div>
                    <div className="text-xs text-slate-500">Last</div>
                    <div className="font-mono text-lg font-semibold text-slate-900 tabular-nums">
                      {summary.lastPlace}
                    </div>
                  </div>
                  <div>
                    <div className="text-xs text-slate-500">Opened</div>
                    <div className="text-sm font-semibold text-slate-900 mt-1">
                      {summary.humanSide === 1 ? 'You' : 'Computer'}
                    </div>
                  </div>
                </div>

                <div className="flex flex-col gap-2">
                  <button
                    type="button"
                    data-start="true"
                    onClick={() => startMatch(humanSide)}
                    className="w-full min-h-[44px] px-4 py-2.5 text-sm font-semibold text-white bg-slate-900 hover:bg-slate-800 rounded-xl transition-colors"
                  >
                    Play Again
                  </button>
                  <div className="grid grid-cols-2 gap-2">
                    <button
                      type="button"
                      onClick={() => setInspectingBoard(true)}
                      className="min-h-[42px] px-3 py-2 text-xs font-semibold text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-xl transition-colors whitespace-nowrap"
                    >
                      Inspect Board
                    </button>
                    <button
                      type="button"
                      onClick={returnToTitle}
                      className="min-h-[42px] px-3 py-2 text-xs font-semibold text-slate-700 bg-slate-100 hover:bg-slate-200 rounded-xl transition-colors whitespace-nowrap"
                    >
                      Switch Side
                    </button>
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Accessible Column Drop Strip aligned pixel-for-pixel with columns A-I */}
        {phase !== 'title' && (
          <div className="w-full">
            <div
              className="grid grid-cols-9 gap-1 sm:gap-1.5"
              style={
                gridLayout
                  ? { marginLeft: `${gridLayout.leftPx}px`, width: `${gridLayout.widthPx}px` }
                  : undefined
              }
              role="group"
              aria-label="Drop stone by column"
            >
              {COL_LABELS.map((label, colIdx) => {
                const full = position.heights[colIdx] >= HEIGHT;
                const disabled = !isHumanTurn || full;
                return (
                  <button
                    key={label}
                    type="button"
                    disabled={disabled}
                    aria-label={`Drop in column ${label}`}
                    onMouseEnter={() => isHumanTurn && setHoverCol(colIdx)}
                    onMouseLeave={() => setHoverCol(null)}
                    onClick={(e) => {
                      e.currentTarget.blur();
                      handleHumanDrop(colIdx);
                    }}
                    className={`min-h-[44px] sm:min-h-[40px] rounded-lg font-mono text-xs sm:text-sm font-semibold border transition-colors tabular-nums focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-blue-600 ${
                      disabled
                        ? 'bg-slate-100 border-slate-200 text-slate-400 cursor-not-allowed'
                        : hoverCol === colIdx
                          ? 'bg-slate-900 border-slate-900 text-white'
                          : 'bg-white border-slate-200 text-slate-700 hover:bg-slate-100'
                    }`}
                  >
                    {colIdx + 1}
                  </button>
                );
              })}
            </div>
          </div>
        )}

        {/* Quiet Single-Line Control Hint */}
        {phase === 'gameover' && inspectingBoard ? (
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => setInspectingBoard(false)}
              className="min-h-[40px] px-4 py-2 text-xs font-semibold text-white bg-slate-900 rounded-lg hover:bg-slate-800"
            >
              Show Summary
            </button>
            <button
              type="button"
              data-start="true"
              onClick={() => startMatch(humanSide)}
              className="min-h-[40px] px-4 py-2 text-xs font-semibold text-slate-700 bg-white border border-slate-200 rounded-lg hover:bg-slate-50"
            >
              Play Again
            </button>
          </div>
        ) : (
          <p className="text-xs text-slate-500 text-center">
            Click board or press 1–9 · Arrow keys + Enter · U Undo · M Mute
          </p>
        )}
      </div>
    </main>
  );
}
